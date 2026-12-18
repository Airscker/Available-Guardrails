"""Train CIFAR-100 classifiers and write prediction traces for the confirmation study.

CIFAR-100 has 100 fine classes grouped into 20 fixed superclasses, which serve as
the declared semantic boundaries.  For each independent training seed we train a
CIFAR ResNet-18 (main predictor, with a dropout head for Monte Carlo
disagreement) and a small auxiliary CNN, and record the shared trace features
for every image of the official test set.  The binary release of the dataset is
parsed directly (no unpickling of downloaded files).

No planning or certification analysis happens here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bandit_tool import paths

ROOT = paths.ROOT
DATA = paths.DATA / "cifar100"
OUT = paths.MODELS / "cifar100"
EPOCHS, AUX_EPOCHS, BATCH, MC_PASSES = 60, 30, 128, 8


def load_split(raw, name):
    data = np.frombuffer(raw[f"cifar-100-binary/{name}.bin"], dtype=np.uint8).reshape(-1, 3074)
    return data[:, 0].astype(int), data[:, 1].astype(int), data[:, 2:].reshape(-1, 3, 32, 32)


def read_release():
    path = DATA / "cifar-100-binary.tar.gz"
    raw = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                raw[member.name] = tar.extractfile(member).read()
    fine_names = raw["cifar-100-binary/fine_label_names.txt"].decode().split()
    coarse_names = raw["cifar-100-binary/coarse_label_names.txt"].decode().split()
    return raw, fine_names, coarse_names, hashlib.sha256(path.read_bytes()).hexdigest()


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.short(x))


class ResNet18(nn.Module):
    def __init__(self, classes=100, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        layers, cin = [], 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [Block(cin, cout, stride), Block(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(512, classes)

    def forward(self, x):
        x = F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)
        return self.fc(self.drop(x))


class SmallCNN(nn.Module):
    def __init__(self, classes=100):
        super().__init__()
        def unit(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.body = nn.Sequential(unit(3, 64), unit(64, 128), unit(128, 256))
        self.fc = nn.Linear(256, classes)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.body(x), 1).flatten(1))


MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


def augment(x, gen):
    n = x.shape[0]
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), generator=gen, device=x.device)
    j = torch.randint(0, 9, (n,), generator=gen, device=x.device)
    rows = (i.view(n, 1) + torch.arange(32, device=x.device).view(1, 32))
    cols = (j.view(n, 1) + torch.arange(32, device=x.device).view(1, 32))
    out = padded[torch.arange(n, device=x.device).view(n, 1, 1, 1), torch.arange(3, device=x.device).view(1, 3, 1, 1),
                 rows.view(n, 1, 32, 1), cols.view(n, 1, 1, 32)]
    flip = torch.rand(n, generator=gen, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def train(model, x, y, epochs, seed, device):
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = epochs * (len(x) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps, pct_start=0.15,
                                                anneal_strategy="cos")
    scaler = torch.amp.GradScaler()
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(len(x), generator=gen, device=device)
        for b in range(len(x) // BATCH):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            xb = augment(x[idx], gen)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(xb), y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, x, mc=False):
    outs = []
    for b in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.float16):
            outs.append(F.softmax(model(x[b:b + 1000]).float(), dim=1))
    return torch.cat(outs)


@torch.no_grad()
def mc_votes(model, x, pred, seed):
    torch.manual_seed(seed)
    model.eval(); model.drop.train()
    agree = torch.zeros(len(x), device=x.device)
    for _ in range(MC_PASSES):
        agree += (predict(model, x).argmax(1) == pred).float()
    model.drop.eval()
    return agree / MC_PASSES


def run_seed(seed, device_index):
    device = torch.device(f"cuda:{device_index}")
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    raw, fine_names, coarse_names, release_sha = read_release()
    _, ytr, xtr = load_split(raw, "train")
    _, yte, xte = load_split(raw, "test")
    to = lambda a: ((torch.tensor(a, dtype=torch.float32, device=device) / 255.0) - MEAN.to(device)) / STD.to(device)
    xtr_t, xte_t = to(xtr).contiguous(memory_format=torch.channels_last), to(xte).contiguous(memory_format=torch.channels_last)
    ytr_t = torch.tensor(ytr, device=device)
    began = time.monotonic()
    main = train(ResNet18().to(device).to(memory_format=torch.channels_last), xtr_t, ytr_t, EPOCHS, 1000 + seed, device)
    aux = train(SmallCNN().to(device).to(memory_format=torch.channels_last), xtr_t, ytr_t, AUX_EPOCHS, 2000 + seed, device)
    P = predict(main, xte_t); P2 = predict(aux, xte_t)
    pred = P.argmax(1)
    votes = mc_votes(main, xte_t, pred, 3000 + seed)
    top2 = P.topk(2, dim=1)
    P, P2, pred, votes = P.cpu().numpy(), P2.cpu().numpy(), pred.cpu().numpy(), votes.cpu().numpy()
    margin = top2.values[:, 0].cpu().numpy() - top2.values[:, 1].cpu().numpy()
    rows = []
    for k in range(len(yte)):
        rows.append({"split": "eval", "true": fine_names[yte[k]], "pred": fine_names[pred[k]],
                     "conf": float(P[k, pred[k]]), "margin": float(margin[k]),
                     "entropy": float(-(P[k] * np.log(P[k] + 1e-12)).sum()),
                     "mc_disagree": float(1.0 - votes[k]),
                     "m2_agree": float(P2[k].argmax() == pred[k]), "m2_conf": float(P2[k, pred[k]])})
    path = OUT / "traces" / f"resnet18-cifar100.model-seed-{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    info = {"seed": seed, "device": device_index, "train_seconds": time.monotonic() - began,
            "test_accuracy": float(np.mean(pred == yte)), "aux_test_accuracy": float(np.mean(P2.argmax(1) == yte)),
            "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "release_sha256": release_sha}
    (OUT / "traces" / f"resnet18-cifar100.model-seed-{seed}.info.json").write_text(json.dumps(info, indent=2))
    return info


def write_superclasses():
    raw, fine_names, coarse_names, _ = read_release()
    coarse, fine, _ = load_split(raw, "train")
    mapping = {}
    for c, f in zip(coarse, fine):
        name = fine_names[f]
        if mapping.setdefault(name, coarse_names[c]) != coarse_names[c]:
            raise ValueError("fine class with two superclasses")
    if len(mapping) != 100 or len(set(mapping.values())) != 20:
        raise ValueError("unexpected CIFAR-100 hierarchy")
    (DATA / "superclasses.json").write_text(json.dumps(mapping, indent=1, sort_keys=True))
    return mapping


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    a = parser.parse_args()
    EPOCHS = a.epochs
    write_superclasses()
    for s in a.seeds:
        print(json.dumps(run_seed(s, a.device)), flush=True)
    print(json.dumps({"python": platform.python_version(), "torch": torch.__version__}), flush=True)
