"""Q5: does cross-fitting the selection beat a single 50/50 planning split?

The held-out planner scores its candidates on one half of the planning data.
Holding the candidate pool fixed (built once on the full planning set), we compare
three ways of spending the planning data on selection, all evaluated on paired
certification draws with the same first-failure certifier:

  half   : score every candidate on one random 50% of the planning data.
  full   : score every candidate on all of the planning data.
  kfold  : 5-fold cross-fit, i.e. average each candidate's frozen-plan score over
           five disjoint folds of the planning data.

Because the pool is identical for all three, the comparison isolates the effect
of how much planning data scores the candidates.  If cross-fitting recovered a
large share of the oracle gap, `full`/`kfold` would beat `half` substantially.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bandit_tool.synthetic import granularity_scaling as gen
from bandit_tool.synthetic import power_frontier as base
from bandit_tool.synthetic import cross_validated_power as cv
from bandit_tool.synthetic.selection_mechanism import evaluate_many
from bandit_tool import paths

RNG_SEED = 2024
DRAWS = 10
REPEATS = 80
KFOLDS = 5
UNITS = (3, 8)


def cells():
    out = []
    for n in (800, 3200):
        for K in (12, 40):
            for traffic in ("balanced", "zipf"):
                for het in ("homogeneous", "heterogeneous"):
                    for score in ("strong", "weak"):
                        out.append(dict(n=n, K=K, traffic=traffic, heterogeneity=het,
                                        score=score, tau=0.9, delta=0.1))
    return out


def split_folds(counts, k, rng):
    """Split integer counts into k disjoint folds by per-cell multinomial."""
    flat = counts.ravel()
    folds = np.zeros((k,) + flat.shape, dtype=int)
    for i, c in enumerate(flat):
        if c:
            folds[:, i] = rng.multinomial(int(c), np.full(k, 1.0 / k))
    return [folds[f].reshape(counts.shape) for f in range(k)]


def best(scores):
    b = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[b] + 1e-12:
            b = i
    return b


def run():
    rng = np.random.default_rng(RNG_SEED)
    cov = {"half": [], "full": [], "kfold": []}
    diff_full, diff_kfold = [], []
    for cell in cells():
        pop = gen._population_probabilities(cell)
        n_plan = cell["n"] // 5
        n_cert = cell["n"] - n_plan
        for draw in range(DRAWS):
            plan = rng.multinomial(n_plan, pop.ravel()).reshape(pop.shape)
            cert = rng.multinomial(n_cert, pop.ravel(), size=REPEATS).reshape((REPEATS,) + pop.shape)
            order = gen._rank_groups(plan)
            support = plan.sum(axis=(1, 2))
            half_a, half_b = cv._split_counts(plan, int(rng.integers(1 << 30)))
            folds = split_folds(plan, KFOLDS, rng)
            for units in UNITS:
                if units > cell["K"]:
                    continue
                maps = [base._balanced_support_mapping(order, support, units),
                        base._equal_count_mapping(order, units),
                        np.asarray(base._plugin_plan(plan, n_cert, cell, units).mapping)]
                for _ in range(5):
                    o = rng.permutation(cell["K"])
                    maps.append(base._balanced_support_mapping(o, support, units))
                starts = [base._best_starts(plan, m, n_cert, cell["tau"], cell["delta"]) for m in maps]

                cov_cache = {}
                def realized(i):
                    if i not in cov_cache:
                        c, _ = evaluate_many(maps[i], starts[i], cert, pop, cell["tau"], cell["delta"])
                        cov_cache[i] = float(np.mean(c))
                    return cov_cache[i]

                s_half = [cv._score_frozen_plan(half_b, maps[i], starts[i], n_cert, cell)
                          for i in range(len(maps))]
                s_full = [cv._score_frozen_plan(plan, maps[i], starts[i], n_cert, cell)
                          for i in range(len(maps))]
                s_kfold = [float(np.mean([cv._score_frozen_plan(f, maps[i], starts[i], n_cert, cell)
                                          for f in folds])) for i in range(len(maps))]
                c_half = realized(best(s_half))
                c_full = realized(best(s_full))
                c_kfold = realized(best(s_kfold))
                cov["half"].append(c_half); cov["full"].append(c_full); cov["kfold"].append(c_kfold)
                diff_full.append(c_full - c_half); diff_kfold.append(c_kfold - c_half)
    summary = {
        "draws": DRAWS, "repeats": REPEATS, "kfolds": KFOLDS,
        "n_units": len(cov["half"]),
        "mean_coverage": {k: float(np.mean(v)) for k, v in cov.items()},
        "full_minus_half_mean": float(np.mean(diff_full)),
        "full_minus_half_median": float(np.median(diff_full)),
        "kfold_minus_half_mean": float(np.mean(diff_kfold)),
        "kfold_minus_half_median": float(np.median(diff_kfold)),
    }
    out = paths.RESULTS / "cross_fitting"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate_cross_fitting.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    print(f"units={s['n_units']}  mean coverage: "
          f"half={s['mean_coverage']['half']:.4f} full={s['mean_coverage']['full']:.4f} "
          f"kfold={s['mean_coverage']['kfold']:.4f}")
    print(f"  full - half:  mean={s['full_minus_half_mean']:+.4f} median={s['full_minus_half_median']:+.4f}")
    print(f"  kfold - half: mean={s['kfold_minus_half_mean']:+.4f} median={s['kfold_minus_half_median']:+.4f}")
