"""Population-level study of familywise-budget allocation across reporting units.

The deployed certifier spends an equal Bonferroni share delta/J of the familywise
failure budget on every unit.  This study asks how much expected certified
coverage a frozen, validity-preserving reallocation gamma_1..gamma_J (with
sum gamma_j <= delta) can add over the equal split, at the population level where
traffic q_j and true error r_j are known.  Because each unit is still certified
at its own frozen level gamma_j and a union bound gives sum_j gamma_j <= delta,
any such allocation preserves the same familywise guarantee.

This is an exact population quantity (an opportunity ceiling), not a confidence
bound and not a deployable planner: it uses the true q_j and r_j.  The optimal
allocation is found by an exact (max, +) dynamic program over a fine budget
grid; grid discretization makes the reported gain a slight underestimate of the
true reallocation optimum.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.core.availability import exact_availability
from bandit_tool import paths

RNG_SEED = 0
DELTA = 0.10
DRAWS = 150                       # random unit configurations per cell
GRID_STEPS = 100                  # budget-allocation grid resolution
TAUS = (0.80, 0.90)
JS = (3, 5, 8)
BUDGETS = (800, 3200)
TRAFFIC = ("balanced", "zipf")
ERRORS = ("homogeneous", "heterogeneous")


def draw_traffic(rng, J, kind):
    if kind == "balanced":
        return rng.dirichlet(np.full(J, 4.0))
    base = 1.0 / np.arange(1, J + 1)
    q = base * rng.dirichlet(np.full(J, 1.0)) * J
    return q / q.sum()


def draw_errors(rng, J, alpha, kind):
    if kind == "homogeneous":
        return np.full(J, alpha * rng.uniform(0.45, 0.65))
    return alpha * rng.uniform(0.15, 0.9, size=J)


def unit_table(n, alpha, r, levels):
    """Availability pi_j at each per-unit level in `levels` (vectorized)."""
    if n <= 0:
        return np.zeros(len(levels))
    k = np.arange(n + 1)
    cdf_a = binom.cdf(k, n, alpha)          # increasing in k
    cdf_r = binom.cdf(k, n, r)
    cutoff = np.searchsorted(cdf_a, levels, side="right") - 1
    return np.where(cutoff >= 0, cdf_r[np.clip(cutoff, 0, n)], 0.0)


def coverage_equal(q, n, r, alpha, delta):
    tau = 1.0 - alpha
    lvl = delta / len(q)
    pi = np.array([exact_availability(int(n[j]), float(r[j]), tau, lvl)
                   for j in range(len(q))])
    return float(np.dot(q, pi))


def coverage_optimal(q, n, r, alpha, delta, steps):
    """Exact optimal separable allocation of an integer budget grid via DP.

    Budget is discretized into `steps` units of delta/steps.  For unit j, value
    table V_j[g] is q_j*pi_j at per-unit level g*delta/steps.  A (max,+) DP over
    the shared budget maximizes total coverage under sum_j g_j <= steps; step
    functions are handled exactly (unlike a myopic single-step greedy).
    """
    J = len(q)
    levels = np.arange(0, steps + 1) * (delta / steps)      # include level 0
    values = [q[j] * unit_table(int(n[j]), alpha, float(r[j]), levels)
              for j in range(J)]                            # each length steps+1
    dp = values[0].copy()
    for j in range(1, J):
        V = values[j]
        dp_new = dp.copy()                                  # a=0 case
        for a in range(1, steps + 1):
            cand = dp[:steps + 1 - a] + V[a]
            tail = dp_new[a:]
            np.maximum(tail, cand, out=tail)
        dp = dp_new
    return float(dp[steps])


def run():
    rng = np.random.default_rng(RNG_SEED)
    cells, all_gains = [], []
    for tau in TAUS:
        alpha = 1.0 - tau
        for J in JS:
            for N in BUDGETS:
                for traffic in TRAFFIC:
                    for errkind in ERRORS:
                        gains, eq, op = [], [], []
                        for _ in range(DRAWS):
                            q = draw_traffic(rng, J, traffic)
                            r = draw_errors(rng, J, alpha, errkind)
                            n = np.floor(N * q).astype(int)
                            c_eq = coverage_equal(q, n, r, alpha, DELTA)
                            c_op = coverage_optimal(q, n, r, alpha, DELTA, GRID_STEPS)
                            gains.append(c_op - c_eq); eq.append(c_eq); op.append(c_op)
                        gains = np.asarray(gains)
                        all_gains.append(gains)
                        cells.append({
                            "tau": tau, "J": J, "budget": N,
                            "traffic": traffic, "errors": errkind,
                            "mean_equal": float(np.mean(eq)),
                            "mean_optimal": float(np.mean(op)),
                            "mean_gain": float(np.mean(gains)),
                            "median_gain": float(np.median(gains)),
                            "max_gain": float(np.max(gains)),
                            "frac_gt_0.01": float(np.mean(gains > 0.01)),
                        })
    g = np.concatenate(all_gains)
    summary = {
        "delta": DELTA, "draws_per_cell": DRAWS, "grid_steps": GRID_STEPS,
        "n_cells": len(cells), "n_configs": int(g.size),
        "overall_mean_gain": float(np.mean(g)),
        "overall_median_gain": float(np.median(g)),
        "overall_max_gain": float(np.max(g)),
        "overall_frac_gt_0.01": float(np.mean(g > 0.01)),
        "overall_frac_gt_0.05": float(np.mean(g > 0.05)),
        "cells": cells,
    }
    out = paths.RESULTS / "budget_allocation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate_budget_allocation.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    print(f"configs={s['n_configs']}  mean_gain={s['overall_mean_gain']:.4f}  "
          f"median={s['overall_median_gain']:.4f}  max={s['overall_max_gain']:.4f}  "
          f"frac>0.01={s['overall_frac_gt_0.01']:.3f}  frac>0.05={s['overall_frac_gt_0.05']:.3f}")
    cs = sorted(s["cells"], key=lambda c: c["mean_gain"], reverse=True)
    for c in cs[:5]:
        print(f"  top: tau={c['tau']} J={c['J']} N={c['budget']} {c['traffic']}/{c['errors']}"
              f"  mean_gain={c['mean_gain']:.4f} max={c['max_gain']:.4f}")
    lo = min(s["cells"], key=lambda c: c["mean_gain"])
    print(f"  min cell mean_gain={lo['mean_gain']:.4f} ({lo['traffic']}/{lo['errors']} J={lo['J']} tau={lo['tau']})")
