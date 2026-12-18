"""Q6: does an uncertainty-aware error estimate improve deployable budget allocation?

The deployable allocator (budget_allocation_deployable.py) scores a per-unit
level gamma by qhat * pi(nhat, rhat; gamma) with the Jeffreys plug-in
rhat = (e + 1/2)/(m + 1).  This study compares three error rules for the
allocation decision, all evaluated on the same truth by exact integration over
random certification support:

  jeffreys    : plug in the Jeffreys posterior mean rhat.
  ucb         : plug in an upper posterior quantile of r (pessimistic planning).
  predictive  : replace pi(nhat, rhat) by the posterior-predictive availability
                E_{r ~ Beta(e+1/2, m-e+1/2)}[pi(nhat, r; gamma)], which equals the
                Beta-Binomial CDF at the passing cutoff.

A better rule should recover a larger share of the population budget-allocation
opportunity.  Validity is unaffected: the certifier still tests each unit at its
frozen level gamma_j and a union bound gives familywise level delta.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, beta, betabinom

from bandit_tool.core.availability import integrated_start_coverage
from bandit_tool import paths

RNG_SEED = 0
DELTA = 0.10
TRUTHS = 60
GRID_STEPS = 100
UCB_Q = 0.75
TAUS = (0.80, 0.90)
JS = (3, 5, 8)
BUDGETS = (800, 3200)
TRAFFIC = ("balanced", "zipf")
ERRORS = ("homogeneous", "heterogeneous")


def draw_traffic(rng, J, kind):
    if kind == "balanced":
        return rng.dirichlet(np.full(J, 4.0))
    q = (1.0 / np.arange(1, J + 1)) * rng.dirichlet(np.full(J, 1.0)) * J
    return q / q.sum()


def draw_errors(rng, J, alpha, kind):
    if kind == "homogeneous":
        return np.full(J, alpha * rng.uniform(0.45, 0.65))
    return alpha * rng.uniform(0.15, 0.9, size=J)


def cutoffs_for(n, alpha, levels):
    """Passing error cutoff e*(n, alpha, level) for each level (vectorized)."""
    if n <= 0:
        return np.full(len(levels), -1)
    k = np.arange(n + 1)
    cdf_a = binom.cdf(k, n, alpha)
    return np.searchsorted(cdf_a, levels, side="right") - 1


def value_table(n, alpha, levels, rule, e, m, q):
    """q * availability at each level under the chosen error rule."""
    if n <= 0:
        return np.zeros(len(levels))
    cut = cutoffs_for(n, alpha, levels)
    a, b = e + 0.5, m - e + 0.5
    if rule == "predictive":
        pi = np.where(cut >= 0, betabinom.cdf(np.clip(cut, 0, n), n, a, b), 0.0)
    else:
        r = (e + 0.5) / (m + 1.0) if rule == "jeffreys" else float(beta.ppf(UCB_Q, a, b))
        cdf_r = binom.cdf(np.arange(n + 1), n, r)
        pi = np.where(cut >= 0, cdf_r[np.clip(cut, 0, n)], 0.0)
    return q * pi


def allocate(values, steps, delta):
    J = len(values)
    dp = np.full((J, steps + 1), -np.inf)
    back = np.zeros((J, steps + 1), dtype=int)
    dp[0] = values[0]
    for j in range(1, J):
        for g in range(steps + 1):
            a = np.arange(g + 1)
            cand = dp[j - 1][g - a] + values[j][a]
            bi = int(np.argmax(cand)); dp[j][g] = cand[bi]; back[j][g] = bi
    g, alloc = steps, np.zeros(J, dtype=int)
    for j in range(J - 1, 0, -1):
        a = int(back[j][g]); alloc[j] = a; g -= a
    alloc[0] = g
    return alloc * (delta / steps)


def realized(N, q, r, tau, gammas):
    return float(sum(integrated_start_coverage(N, float(q[j]), float(r[j]), tau,
                                                float(max(gammas[j], 1e-12)))
                     for j in range(len(q))))


def run():
    rng = np.random.default_rng(RNG_SEED)
    rules = ("jeffreys", "ucb", "predictive")
    gains = {rule: [] for rule in rules}
    levels = np.arange(0, GRID_STEPS + 1) * (DELTA / GRID_STEPS)
    for tau in TAUS:
        alpha = 1.0 - tau
        for J in JS:
            for N in BUDGETS:
                for traffic in TRAFFIC:
                    for errkind in ERRORS:
                        for _ in range(TRUTHS):
                            q = draw_traffic(rng, J, traffic)
                            r = draw_errors(rng, J, alpha, errkind)
                            m = rng.binomial(N, q)
                            e = rng.binomial(m, np.clip(r, 0, 1))
                            qhat = np.where(m > 0, m / N, 1.0 / N)
                            nhat = np.floor(N * qhat).astype(int)
                            equal = np.full(J, DELTA / J)
                            cov_e = realized(N, q, r, tau, equal)
                            for rule in rules:
                                V = [value_table(int(nhat[j]), alpha, levels, rule,
                                                 int(e[j]), int(m[j]), float(qhat[j]))
                                     for j in range(J)]
                                gamma = allocate(V, GRID_STEPS, DELTA)
                                gains[rule].append(realized(N, q, r, tau, gamma) - cov_e)
    summary = {"delta": DELTA, "truths_per_cell": TRUTHS, "ucb_quantile": UCB_Q,
               "n_truths": len(gains["jeffreys"])}
    for rule in rules:
        g = np.asarray(gains[rule])
        summary[rule] = {"mean_gain": float(np.mean(g)),
                         "median_gain": float(np.median(g)),
                         "frac_positive": float(np.mean(g > 1e-6)),
                         "min_gain": float(np.min(g)), "max_gain": float(np.max(g))}
    out = paths.RESULTS / "budget_estimators"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate_budget_estimators.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    for rule in ("jeffreys", "ucb", "predictive"):
        d = s[rule]
        print(f"{rule:11s}: mean_gain={d['mean_gain']:.4f} median={d['median_gain']:.4f} "
              f"frac+={d['frac_positive']:.3f} range=[{d['min_gain']:.3f},{d['max_gain']:.3f}]")
