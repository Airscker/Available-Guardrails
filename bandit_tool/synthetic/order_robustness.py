"""Q7: is the estimated reliability order a good structural prior?

The dynamic program is optimal only over contiguous cuts of one frozen order
(by planning error, then mean score, then identifier).  This study asks whether
that order is actually a good one, by comparing the realized certified coverage
of the support-balanced partition built on the reliability order against the same
rule built on many random orders, on the synthetic cells and with the same
first-failure certifier as the main study.

If the reliability order were a strong prior, its partition would reliably beat
random orders.  We report how often it beats the median random order, how often
it beats the best of R random orders, and the average gap.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bandit_tool.synthetic import granularity_scaling as gen
from bandit_tool.synthetic import power_frontier as base
from bandit_tool.synthetic.selection_mechanism import evaluate_many
from bandit_tool import paths

RNG_SEED = 777
DRAWS = 10
REPEATS = 80
R_RANDOM = 20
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


def run():
    rng = np.random.default_rng(RNG_SEED)
    beats_median, beats_best, gaps_to_mean, gaps_to_best = [], [], [], []
    rel_cov_all, rand_mean_all = [], []
    for cell in cells():
        pop = gen._population_probabilities(cell)
        n_plan = cell["n"] // 5
        n_cert = cell["n"] - n_plan
        for draw in range(DRAWS):
            plan = rng.multinomial(n_plan, pop.ravel()).reshape(pop.shape)
            cert = rng.multinomial(n_cert, pop.ravel(), size=REPEATS).reshape((REPEATS,) + pop.shape)
            order = gen._rank_groups(plan)
            support = plan.sum(axis=(1, 2))
            for units in UNITS:
                if units > cell["K"]:
                    continue

                def coverage(m):
                    t = base._best_starts(plan, m, n_cert, cell["tau"], cell["delta"])
                    c, _ = evaluate_many(m, t, cert, pop, cell["tau"], cell["delta"])
                    return float(np.mean(c))

                rel = coverage(base._balanced_support_mapping(order, support, units))
                rand = []
                for _ in range(R_RANDOM):
                    o = rng.permutation(cell["K"])
                    rand.append(coverage(base._balanced_support_mapping(o, support, units)))
                rand = np.asarray(rand)
                beats_median.append(float(rel > np.median(rand) + 1e-9))
                beats_best.append(float(rel >= np.max(rand) - 1e-9))
                gaps_to_mean.append(rel - float(np.mean(rand)))
                gaps_to_best.append(rel - float(np.max(rand)))
                rel_cov_all.append(rel); rand_mean_all.append(float(np.mean(rand)))
    summary = {
        "draws": DRAWS, "repeats": REPEATS, "random_orders": R_RANDOM,
        "n_units": len(beats_median),
        "reliability_beats_median_random": float(np.mean(beats_median)),
        "reliability_beats_best_of_random": float(np.mean(beats_best)),
        "mean_gap_reliability_minus_mean_random": float(np.mean(gaps_to_mean)),
        "mean_gap_reliability_minus_best_random": float(np.mean(gaps_to_best)),
        "mean_reliability_coverage": float(np.mean(rel_cov_all)),
        "mean_random_coverage": float(np.mean(rand_mean_all)),
    }
    out = paths.RESULTS / "order_robustness"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate_order_robustness.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    print(f"units={s['n_units']}")
    print(f"  reliability beats median random: {s['reliability_beats_median_random']:.3f}")
    print(f"  reliability beats best-of-{s['random_orders']} random: {s['reliability_beats_best_of_random']:.3f}")
    print(f"  mean gap to mean random:  {s['mean_gap_reliability_minus_mean_random']:+.4f}")
    print(f"  mean gap to best random:  {s['mean_gap_reliability_minus_best_random']:+.4f}")
    print(f"  mean coverage reliability={s['mean_reliability_coverage']:.4f} random={s['mean_random_coverage']:.4f}")
