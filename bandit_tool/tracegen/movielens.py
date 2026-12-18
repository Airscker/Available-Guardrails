"""
Application family: recommendation (serve vs. withhold, per-genre floors)
=========================================================================
MovieLens ML-1M. Event: the system considers recommending item i to user u
(candidate pool = held-out rated pairs, standard offline evaluation).
Contract: served recommendations of every genre must be liked
(rating >= 4) at rate >= tau. Group = item's primary genre (18, naturally
imbalanced). Base model: matrix-factorization classifier (BCE on liked).
Signals: MF prob (conf), |p-0.5| margin analogue, binary entropy,
MC-dropout disagreement (same-model resampling), and an item-item cosine
kNN second model (structurally different family).

Serve-candidates (MF prob >= 0.5) are emitted in the gate trace schema:
pred = genre, true = genre if liked else __oos__ (shared trace schema). Recsys-native stakes: feedback is censored by construction
(you observe outcomes only for what you serve), and cold-start groups are
the zero-shot statistics-conditioning case.

Usage: CUDA_VISIBLE_DEVICES=0 python -m bandit_tool.tracegen.movielens
Output: results/models/applications/traces_rec.jsonl
"""
import json
import os
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn as nn
from bandit_tool import paths

ROOT = os.environ.get("MOVIELENS_DIR", str(paths.DATA / "movielens"))
EPOCHS, DIM, BS, LR, MC_T = 8, 64, 8192, 1e-2, 8


def load_ml1m():
    os.makedirs(ROOT, exist_ok=True)
    zpath = os.path.join(ROOT, "ml-1m.zip")
    if not os.path.exists(os.path.join(ROOT, "ml-1m", "ratings.dat")):
        urllib.request.urlretrieve(
            "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(ROOT)
    ratings, genres = [], {}
    with open(os.path.join(ROOT, "ml-1m", "movies.dat"),
              encoding="latin-1") as f:
        for line in f:
            mid, _, gs = line.strip().split("::")
            genres[int(mid)] = gs.split("|")[0]
    with open(os.path.join(ROOT, "ml-1m", "ratings.dat"),
              encoding="latin-1") as f:
        for line in f:
            u, m, r, _ = line.strip().split("::")
            ratings.append((int(u), int(m), int(r)))
    return ratings, genres


class MF(nn.Module):
    def __init__(self, nu, ni, dim):
        super().__init__()
        self.U = nn.Embedding(nu, dim)
        self.I = nn.Embedding(ni, dim)
        self.bu = nn.Embedding(nu, 1)
        self.bi = nn.Embedding(ni, 1)
        self.drop = nn.Dropout(0.2)
        nn.init.normal_(self.U.weight, std=0.05)
        nn.init.normal_(self.I.weight, std=0.05)
        nn.init.zeros_(self.bu.weight)
        nn.init.zeros_(self.bi.weight)

    def forward(self, u, i):
        eu, ei = self.drop(self.U(u)), self.drop(self.I(i))
        return (eu * ei).sum(-1) + self.bu(u).squeeze(-1) \
            + self.bi(i).squeeze(-1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    ratings, genres = load_ml1m()
    users = sorted({u for u, _, _ in ratings})
    items = sorted({m for _, m, _ in ratings})
    ui = {u: j for j, u in enumerate(users)}
    ii = {m: j for j, m in enumerate(items)}
    R = np.array([(ui[u], ii[m], 1 if r >= 4 else 0, m)
                  for u, m, r in ratings], dtype=np.int64)
    perm = rng.permutation(len(R))
    n_ev, n_te = int(0.1 * len(R)), int(0.1 * len(R))
    te, ev, tr = (R[perm[:n_te]], R[perm[n_te:n_te + n_ev]],
                  R[perm[n_te + n_ev:]])
    print(f"train {len(tr)} eval {len(ev)} test {len(te)} | "
          f"users {len(users)} items {len(items)} | "
          f"liked rate {R[:, 2].mean():.3f}", flush=True)

    # ---------------- MF base model
    torch.manual_seed(0)
    m = MF(len(users), len(items), DIM).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    trt = torch.tensor(tr[:, :3], device=device)
    for ep in range(EPOCHS):
        idx = torch.randperm(len(trt), device=device)
        for b in range(0, len(trt), BS):
            j = idx[b:b + BS]
            u, i, y = trt[j, 0], trt[j, 1], trt[j, 2].float()
            loss = bce(m(u, i), y)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep + 1}/{EPOCHS} loss {loss.item():.4f}", flush=True)

    @torch.no_grad()
    def probs(split, mc=False):
        m.train(mc)
        u = torch.tensor(split[:, 0], device=device)
        i = torch.tensor(split[:, 1], device=device)
        out = []
        for b in range(0, len(u), 65536):
            out.append(torch.sigmoid(m(u[b:b + 65536],
                                       i[b:b + 65536])).cpu())
        return torch.cat(out).numpy()

    # ---------------- item-kNN second model (structurally different)
    from scipy.sparse import csr_matrix
    liked_tr = tr[tr[:, 2] == 1]
    X = csr_matrix((np.ones(len(liked_tr)),
                    (liked_tr[:, 0], liked_tr[:, 1])),
                   shape=(len(users), len(items)))
    norms = np.sqrt(X.power(2).sum(0)).A.ravel() + 1e-8
    def knn_scores(split):
        out = np.zeros(len(split))
        S = X.T @ X  # item-item co-occurrence (compute once)
        S = S.multiply(1.0 / norms).T.multiply(1.0 / norms).tocsr()
        S.setdiag(0)
        for j, (u, i, _, _) in enumerate(split):
            row = X.getrow(u).indices
            if len(row):
                out[j] = S[i, row].sum() / (len(row) ** 0.5)
        return out

    # Platt-map kNN score to a probability on a train subsample
    from sklearn.linear_model import LogisticRegression
    sub = tr[rng.permutation(len(tr))[:100_000]]
    ks_sub = knn_scores(sub)
    pl = LogisticRegression(max_iter=1000)
    pl.fit(ks_sub[:, None], sub[:, 2])

    def emit(split, name, f):
        p = probs(split)
        pmc = np.stack([probs(split, mc=True) for _ in range(MC_T)])
        mc_dis = (pmc.round() != p.round()[None, :]).mean(0)
        k = pl.predict_proba(knn_scores(split)[:, None])[:, 1]
        served = p >= 0.5
        n = 0
        for j in range(len(split)):
            if not served[j]:
                continue
            liked = bool(split[j, 2])
            g = genres.get(int(split[j, 3]), "Unknown")
            ent = -(p[j] * np.log(p[j] + 1e-12)
                    + (1 - p[j]) * np.log(1 - p[j] + 1e-12)) / np.log(2)
            f.write(json.dumps({
                "split": name, "text": f"{name}_{j}",
                "true": g if liked else "__oos__", "pred": g,
                "conf": float(p[j]),
                "margin": float(abs(p[j] - 0.5) * 2),
                "entropy": float(ent),
                "mc_disagree": float(mc_dis[j]),
                "m2_agree": float((k[j] >= 0.5) == (p[j] >= 0.5)),
                "m2_conf": float(k[j]),
            }) + "\n")
            n += 1
        acc = np.mean([bool(s[2]) for s, sv in zip(split, served) if sv])
        print(f"{name}: {n} serve-candidates, precision-if-all-served "
              f"{acc:.4f}", flush=True)

    out = paths.MODELS / "applications" / "traces_rec.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        emit(ev, "eval", f)
        emit(te, "test", f)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
