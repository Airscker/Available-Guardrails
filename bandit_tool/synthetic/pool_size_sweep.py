"""Does enlarging the random candidate pool, or adding structured candidates,
help held-out selection?

For each synthetic cell we build up to 100 random-order support-balanced
partitions plus the three structured candidates (support-balanced, equal-count,
direct plug-in), score every candidate once on the selection split, and then, for
each pool size R in {1,5,10,25,50,100}, compare two selectors evaluated on paired
certification draws: held-out selection over the first R random candidates, and
held-out selection over those R random candidates together with the three
structured ones.  Reuses the frozen mechanism study's candidate construction and
first-failure certifier so numbers are directly comparable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bandit_tool.synthetic import granularity_scaling as gen
from bandit_tool.synthetic import power_frontier as base
from bandit_tool.synthetic import cross_validated_power as cv
from bandit_tool.core import availability as power
from bandit_tool.synthetic.selection_mechanism import evaluate_many
from bandit_tool import paths

RNG_SEED = 12345
DRAWS = 8
REPEATS = 60
R_MAX = 100
POOL_SIZES = (1, 5, 10, 25, 50, 100)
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


def best(scores, ids):
    b = ids[0]
    for i in ids[1:]:
        if scores[i] > scores[b] + 1e-12:
            b = i
    return b


def run():
    rng = np.random.default_rng(RNG_SEED)
    # accumulate mean realized coverage per (pool_size, pool_type)
    rand_cov = {R: [] for R in POOL_SIZES}
    full_cov = {R: [] for R in POOL_SIZES}
    diffs = {R: [] for R in POOL_SIZES}
    for cell in cells():
        pop = gen._population_probabilities(cell)
        n_plan = cell["n"] // 5
        n_cert = cell["n"] - n_plan
        for draw in range(DRAWS):
            plan = rng.multinomial(n_plan, pop.ravel()).reshape(pop.shape)
            construction, selection = cv._split_counts(plan, int(rng.integers(1 << 30)))
            cert = rng.multinomial(n_cert, pop.ravel(), size=REPEATS).reshape((REPEATS,) + pop.shape)
            order = gen._rank_groups(construction)
            support = construction.sum(axis=(1, 2))
            for units in UNITS:
                if units > cell["K"]:
                    continue
                structured = [
                    base._balanced_support_mapping(order, support, units),
                    base._equal_count_mapping(order, units),
                    np.asarray(base._plugin_plan(construction, n_cert, cell, units).mapping),
                ]
                randoms = []
                for _ in range(R_MAX):
                    o = rng.permutation(cell["K"])
                    randoms.append(base._balanced_support_mapping(o, support, units))
                maps = randoms + structured           # indices 0..R_MAX-1 random, then 3 structured
                starts = [base._best_starts(construction, m, n_cert, cell["tau"], cell["delta"])
                          for m in maps]
                scores = [cv._score_frozen_plan(selection, maps[i], starts[i], n_cert, cell)
                          for i in range(len(maps))]
                # cache realized coverage of a candidate index (evaluate once when selected)
                cov_cache = {}

                def realized(i):
                    if i not in cov_cache:
                        c, _ = evaluate_many(maps[i], starts[i], cert, pop, cell["tau"], cell["delta"])
                        cov_cache[i] = float(np.mean(c))
                    return cov_cache[i]

                for R in POOL_SIZES:
                    rand_ids = list(range(R))
                    full_ids = list(range(R)) + [R_MAX, R_MAX + 1, R_MAX + 2]
                    ir = best(scores, rand_ids)
                    ifu = best(scores, full_ids)
                    cr, cf = realized(ir), realized(ifu)
                    rand_cov[R].append(cr)
                    full_cov[R].append(cf)
                    diffs[R].append(cf - cr)
    summary = {
        "draws": DRAWS, "repeats": REPEATS, "r_max": R_MAX,
        "pool_sizes": list(POOL_SIZES), "n_units_per_size": len(diffs[POOL_SIZES[0]]),
        "random_only_mean_coverage": {R: float(np.mean(rand_cov[R])) for R in POOL_SIZES},
        "full_mean_coverage": {R: float(np.mean(full_cov[R])) for R in POOL_SIZES},
        "full_minus_random_mean": {R: float(np.mean(diffs[R])) for R in POOL_SIZES},
        "full_minus_random_median": {R: float(np.median(diffs[R])) for R in POOL_SIZES},
    }
    out = paths.RESULTS / "pool_size_sweep"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate_pool_size_sweep.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    print("random-only mean coverage by pool size:")
    for R in s["pool_sizes"]:
        print(f"  R={R:3d}: random={s['random_only_mean_coverage'][R]:.4f}  "
              f"full={s['full_mean_coverage'][R]:.4f}  "
              f"full-random mean={s['full_minus_random_mean'][R]:+.4f} "
              f"median={s['full_minus_random_median'][R]:+.4f}")
