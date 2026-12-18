"""
Application family: moderation / trust & safety (auto-block vs. human review)
=============================================================================
civil_comments (HF, no auth). The base model is a 7-way classifier:
non-toxic plus six policy categories (severe, obscene, threat, insult,
identity attack, sexual-explicit; a comment's category is its dominant
subtype score). Predictions of a toxic category are auto-block candidates;
the gate decides block vs. send-to-human-review under per-category
precision floors on enforcement ("a block invoking policy category k must
be justified"). A block is justified iff the comment is actually toxic
(toxicity >= 0.5); the invoked category is the enforcement rule, mirroring
production moderation where miscategorized-but-toxic enforcement stands.

Categories have exactly the head/tail structure of the paper: insult is
common, threat and sexual-explicit are rare -> granularity ladder.

Emits gate-schema traces over block candidates only; non-toxic-predicted
comments are auto-allowed and out of gate scope. Signals: LR confidence +
margin + entropy, ComplementNB agreement, char-ngram second model.

Usage: python -m bandit_tool.tracegen.moderation [--n 300000]
Output: results/models/applications/traces_mod.jsonl (shared trace schema).
"""
import argparse
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from bandit_tool import paths

SUB = ["severe_toxicity", "obscene", "threat", "insult", "identity_attack",
       "sexual_explicit"]
NONTOX = "nontoxic"


def load(n):
    from datasets import load_dataset
    ds = load_dataset("google/civil_comments", split="train")
    rng = np.random.default_rng(0)
    # keep all toxic rows (rare) plus a subsample of non-toxic ones
    tox_idx = [i for i, t in enumerate(ds["toxicity"]) if t >= 0.5]
    non_idx = [i for i, t in enumerate(ds["toxicity"]) if t < 0.5]
    non_idx = list(rng.permutation(non_idx)[: max(n - len(tox_idx), 0)])
    idx = [int(i) for i in rng.permutation(tox_idx + non_idx)]
    sub = ds.select(idx)
    texts = sub["text"]
    tox = np.array(sub["toxicity"])
    S = np.column_stack([np.array(sub[s]) for s in SUB])
    ys, toxic = [], (tox >= 0.5).astype(int)
    for j in range(len(texts)):
        if toxic[j]:
            ys.append(SUB[int(S[j].argmax())] if S[j].max() > 0 else "insult")
        else:
            ys.append(NONTOX)
    return texts, ys, toxic


def main(a):
    texts, ys, toxic = load(a.n)
    n = len(texts)
    ntr, nev = int(0.6 * n), int(0.2 * n)
    sl_tr, sl_ev, sl_te = slice(0, ntr), slice(ntr, ntr + nev), \
        slice(ntr + nev, n)
    print(f"{n} comments | {toxic.sum()} toxic "
          f"({100 * toxic.mean():.1f}%) | train/eval/test "
          f"{ntr}/{nev}/{n - ntr - nev}")
    import collections
    print("category counts:", dict(collections.Counter(ys)))

    vec = TfidfVectorizer(max_features=200_000, ngram_range=(1, 2),
                          min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(texts[sl_tr])
    lr = LogisticRegression(max_iter=1000, C=4.0)
    lr.fit(Xtr, ys[sl_tr.start:sl_tr.stop])
    nb = ComplementNB()
    nb.fit(Xtr, ys[sl_tr.start:sl_tr.stop])
    vec2 = TfidfVectorizer(max_features=200_000, analyzer="char_wb",
                           ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    Xtr2 = vec2.fit_transform(texts[sl_tr])
    lr2 = LogisticRegression(max_iter=1000, C=4.0)
    lr2.fit(Xtr2, ys[sl_tr.start:sl_tr.stop])
    classes = list(lr.classes_)

    def emit(sl, split, f):
        X, X2 = vec.transform(texts[sl]), vec2.transform(texts[sl])
        P, P2 = lr.predict_proba(X), lr2.predict_proba(X2)
        nbhat = nb.predict(X)
        top = np.argsort(-P, axis=1); yh = top[:, 0]
        n_block, n_ok = 0, 0
        for j in range(X.shape[0]):
            pred = classes[yh[j]]
            if pred == NONTOX:          # auto-allow: out of gate scope
                continue
            justified = bool(toxic[sl][j])
            n_block += 1; n_ok += justified
            f.write(json.dumps({
                "split": split, "text": f"{split}_{j}",
                "true": pred if justified else "__oos__",
                "pred": pred,
                "conf": float(P[j, yh[j]]),
                "margin": float(P[j, yh[j]] - P[j, top[j, 1]]),
                "entropy": float(-(P[j] * np.log(P[j] + 1e-12)).sum()
                                 / np.log(len(classes))),
                "mc_disagree": float(nbhat[j] != pred),
                "m2_agree": float(classes[P2[j].argmax()] == pred),
                "m2_conf": float(P2[j, yh[j]]),
            }) + "\n")
        print(f"{split}: {n_block} block candidates, "
              f"precision if all blocked {n_ok / max(n_block, 1):.4f}")

    out = paths.MODELS / "applications" / "traces_mod.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        emit(sl_ev, "eval", f)
        emit(sl_te, "test", f)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300_000)
    main(ap.parse_args())
