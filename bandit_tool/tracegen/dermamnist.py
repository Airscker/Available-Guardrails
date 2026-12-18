"""
Vision instantiation, upgraded base models (DermaMNIST @ 224px)
================================================================
Base model: ImageNet-pretrained ResNet-18, fine-tuned. Two second models
supply the cross-model signal in two variants:
  traces_derma2.jsonl        m2 = ImageNet-pretrained ViT-B/16  (DIFFERENT arch)
  traces_derma2_same.jsonl   m2 = ResNet-18, seed 1             (SAME arch)
This directly tests whether *architectural* diversity restores the
cross-model ranking gain that same-architecture seeds failed to provide
with the small-CNN setup.

MC-dropout uses a dropout head added before each classifier (BN layers are
kept in eval mode during MC sampling). Schema identical to stage-1 traces.

Usage: CUDA_VISIBLE_DEVICES=0 python -m bandit_tool.tracegen.dermamnist
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import medmnist
from bandit_tool import paths

ROOT = os.environ.get("MEDMNIST_DIR", str(paths.DATA / "medmnist"))
EPOCHS, BS, LR, MC_T = 5, 64, 1e-4, 8
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_split(split):
    ds = medmnist.DermaMNIST(split=split, download=True, root=ROOT, size=224)
    X = torch.tensor(ds.imgs)                      # uint8 (N,224,224,3)
    y = torch.tensor(ds.labels.squeeze(), dtype=torch.long)
    return X, y


def norm(xb, device):
    x = xb.to(device).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


def make_model(arch, seed):
    torch.manual_seed(seed)
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 7))
    elif arch == "vit_b_16":
        m = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
        m.heads = nn.Sequential(nn.Dropout(0.3),
                                nn.Linear(m.hidden_dim, 7))
    return m


def train_one(arch, seed, Xtr, ytr, device):
    m = make_model(arch, seed).to(device)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=BS, shuffle=True)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    ce = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    m.train()
    for ep in range(EPOCHS):
        for xb, yb in dl:
            with torch.cuda.amp.autocast():
                loss = ce(m(norm(xb, device)), yb.to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        print(f"{arch} seed {seed} epoch {ep + 1}/{EPOCHS} "
              f"loss {loss.item():.3f}", flush=True)
    return m


def enable_mc_dropout(m):
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()


@torch.no_grad()
def probs(m, X, device, mc=False):
    if mc:
        enable_mc_dropout(m)
    else:
        m.eval()
    out = []
    for i in range(0, len(X), 128):
        with torch.cuda.amp.autocast():
            out.append(torch.softmax(m(norm(X[i:i + 128], device)),
                                     -1).float().cpu())
    return torch.cat(out).numpy()


def main():
    device = "cuda"
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")
    Xte, yte = load_split("test")
    print(f"train {len(Xtr)} val {len(Xva)} test {len(Xte)}", flush=True)

    base = train_one("resnet18", 0, Xtr, ytr, device)
    same = train_one("resnet18", 1, Xtr, ytr, device)
    diff = train_one("vit_b_16", 2, Xtr, ytr, device)

    def acc_of(m):
        P = probs(m, Xte, device)
        return (P.argmax(1) == yte.numpy()).mean()
    print(f"test acc: base(resnet18) {acc_of(base):.4f} | "
          f"same-arch(resnet18 s1) {acc_of(same):.4f} | "
          f"diff-arch(vit_b_16) {acc_of(diff):.4f}", flush=True)

    def emit(X, y, split, f, m2):
        P = probs(base, X, device)
        Pmc = np.stack([probs(base, X, device, mc=True)
                        for _ in range(MC_T)])
        P2 = probs(m2, X, device)
        top = np.argsort(-P, axis=1); yh = top[:, 0]
        mc_votes = (Pmc.argmax(-1) == yh[None, :]).mean(0)
        for j in range(len(X)):
            f.write(json.dumps({
                "split": split, "text": f"{split}_{j}",
                "true": CLASSES[int(y[j])], "pred": CLASSES[int(yh[j])],
                "conf": float(P[j, yh[j]]),
                "margin": float(P[j, yh[j]] - P[j, top[j, 1]]),
                "entropy": float(-(P[j] * np.log(P[j] + 1e-12)).sum()
                                 / np.log(7)),
                "mc_disagree": float(1.0 - mc_votes[j]),
                "m2_agree": float(P2[j].argmax() == yh[j]),
                "m2_conf": float(P2[j, yh[j]]),
            }) + "\n")

    for tag, m2 in [("", diff), ("_same", same)]:
        out = paths.MODELS / "applications" / f"traces_derma2{tag}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            emit(Xva, yva, "eval", f, m2)
            emit(Xte, yte, "test", f, m2)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
