"""Deployable familywise-budget allocation: can an estimator capture the gain?

The companion population study (budget_allocation.py) shows that optimally
reallocating the familywise budget gamma_1..gamma_J over the equal delta/J split
adds substantial expected coverage when the true traffic q_j and error r_j are
known.  Here we ask the deployable question: choose the allocation from a noisy
planning sample, freeze it, and evaluate realized coverage on the truth.

For each drawn truth (q_j, r_j) we draw one planning sample, form Jeffreys error
estimates and frequency traffic estimates, allocate gamma_j by an exact (max,+)
dynamic program on those estimates, and evaluate the frozen policy exactly by
integrating over random certification support at the true (q_j, r_j).  The equal
split is evaluated the same way.  The paired difference is the honest deployable
gain of budget allocation; a positive mean means estimation recovers part of the
population opportunity.  Validity is preserved by construction: each unit is
tested at its own frozen level and a union bound gives familywise level delta.

A separate audit injects unsafe units (r_j > alpha) and confirms that the
allocated procedure's familywise false-certification probability stays at or
below delta, so optimizing the budget does not trade coverage for validity.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.core.availability import exact_availability, integrated_start_coverage
from bandit_tool import paths

RNG_SEED = 0
DELTA = 0.10
TRUTHS = 60                       # independent truths per factorial cell
GRID_STEPS = 100
TAUS = (0.80, 0.90)
JS = (3, 5, 8)
BUDGETS = (800, 3200)             # certification budget N; planning uses the same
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
    if n <= 0:
        return np.zeros(len(levels))
    k = np.arange(n + 1)
    cdf_a = binom.cdf(k, n, alpha)
    cdf_r = binom.cdf(k, n, r)
    cutoff = np.searchsorted(cdf_a, levels, side="right") - 1
    return np.where(cutoff >= 0, cdf_r[np.clip(cutoff, 0, n)], 0.0)


def allocate(qhat, nhat, rhat, alpha, delta, steps):
    """Exact (max,+) DP allocation of the budget grid on ESTIMATED inputs.

    Returns the per-unit levels gamma_j (summing to <= delta) that maximize the
    estimated expected coverage sum_j qhat_j * pi(nhat_j, rhat_j; gamma_j).
    """
    J = len(qhat)
    levels = np.arange(0, steps + 1) * (delta / steps)
    V = [qhat[j] * unit_table(int(nhat[j]), alpha, float(rhat[j]), levels)
         for j in range(J)]
    dp = np.full((J, steps + 1), -np.inf)
    back = np.zeros((J, steps + 1), dtype=int)
    dp[0] = V[0]
    for j in range(1, J):
        for g in range(steps + 1):
            a = np.arange(g + 1)
            cand = dp[j - 1][g - a] + V[j][a]
            bi = int(np.argmax(cand))
            dp[j][g] = cand[bi]
            back[j][g] = bi
    g, alloc = steps, np.zeros(J, dtype=int)
    for j in range(J - 1, 0, -1):
        a = int(back[j][g]); alloc[j] = a; g -= a
    alloc[0] = g
    return alloc * (delta / steps)


def realized_coverage(N_cert, q_true, r_true, tau, gammas):
    return float(sum(
        integrated_start_coverage(N_cert, float(q_true[j]), float(r_true[j]),
                                  tau, float(max(gammas[j], 1e-12)))
        for j in range(len(q_true))
    ))


def run():
    rng = np.random.default_rng(RNG_SEED)
    cells, gains = [], []
    fam_viol_alloc = []   # familywise false-cert probability, allocated procedure
    for tau in TAUS:
        alpha = 1.0 - tau
        for J in JS:
            for N in BUDGETS:
                for traffic in TRAFFIC:
                    for errkind in ERRORS:
                        cell_g = []
                        for _ in range(TRUTHS):
                            q = draw_traffic(rng, J, traffic)
                            r = draw_errors(rng, J, alpha, errkind)
                            # one planning sample -> estimates
                            m = rng.binomial(N, q)
                            e = rng.binomial(m, np.clip(r, 0, 1))
                            qhat = np.where(m > 0, m / N, 1.0 / N)
                            rhat = (e + 0.5) / (m + 1.0)
                            nhat = np.floor(N * qhat).astype(int)
                            gamma = allocate(qhat, nhat, rhat, alpha, DELTA, GRID_STEPS)
                            equal = np.full(J, DELTA / J)
                            cov_a = realized_coverage(N, q, r, tau, gamma)
                            cov_e = realized_coverage(N, q, r, tau, equal)
                            cell_g.append(cov_a - cov_e)
                        cell_g = np.asarray(cell_g)
                        gains.append(cell_g)
                        cells.append({
                            "tau": tau, "J": J, "budget": N, "traffic": traffic,
                            "errors": errkind,
                            "mean_gain": float(np.mean(cell_g)),
                            "median_gain": float(np.median(cell_g)),
                            "wins": int(np.sum(cell_g > 1e-6)),
                            "ties": int(np.sum(np.abs(cell_g) <= 1e-6)),
                            "losses": int(np.sum(cell_g < -1e-6)),
                        })
    g = np.concatenate(gains)

    # Validity audit: mixed safe/unsafe units; confirm familywise false-cert <= delta.
    audit = []
    for tau in TAUS:
        alpha = 1.0 - tau
        for _ in range(2000):
            J = int(rng.integers(3, 9))
            q = rng.dirichlet(np.full(J, 2.0))
            r = np.where(rng.random(J) < 0.5,
                         alpha * rng.uniform(0.2, 0.9, J),          # safe
                         np.clip(alpha + rng.uniform(0.02, 0.3, J), 0, 0.99))  # unsafe
            N = int(rng.choice(BUDGETS))
            m = rng.binomial(N, q); e = rng.binomial(m, np.clip(r, 0, 1))
            qhat = np.where(m > 0, m / N, 1.0 / N)
            rhat = (e + 0.5) / (m + 1.0); nhat = np.floor(N * qhat).astype(int)
            gamma = allocate(qhat, nhat, rhat, alpha, DELTA, GRID_STEPS)
            unsafe = r > alpha
            if not unsafe.any():
                continue
            # P(no unsafe unit certifies) = prod (1 - P_cert_j); familywise viol = 1 - that
            keep = 1.0
            for j in np.flatnonzero(unsafe):
                pj = exact_availability(int(round(N * q[j])), float(r[j]), tau,
                                        float(max(gamma[j], 1e-12)))
                # integrate random support for fidelity
                pj = integrated_start_coverage(N, float(q[j]), float(r[j]), tau,
                                               float(max(gamma[j], 1e-12))) / max(q[j], 1e-12)
                keep *= (1.0 - min(max(pj, 0.0), 1.0))
            audit.append(1.0 - keep)
    audit = np.asarray(audit)

    summary = {
        "delta": DELTA, "truths_per_cell": TRUTHS, "grid_steps": GRID_STEPS,
        "n_cells": len(cells), "n_truths": int(g.size),
        "overall_mean_gain": float(np.mean(g)),
        "overall_median_gain": float(np.median(g)),
        "overall_frac_gt_0.01": float(np.mean(g > 0.01)),
        "overall_frac_positive": float(np.mean(g > 1e-6)),
        "overall_min_gain": float(np.min(g)),
        "overall_max_gain": float(np.max(g)),
        "validity_audit": {
            "n": int(audit.size),
            "mean_familywise_false_cert": float(np.mean(audit)),
            "max_familywise_false_cert": float(np.max(audit)),
            "frac_above_delta": float(np.mean(audit > DELTA + 1e-9)),
        },
        "cells": cells,
    }
    out = paths.RESULTS / "budget_allocation_deployable"
    out.mkdir(parents=True, exist_ok=True)
    (out / "aggregate_budget_allocation_deployable.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    s = run()
    print(f"truths={s['n_truths']} mean_gain={s['overall_mean_gain']:.4f} "
          f"median={s['overall_median_gain']:.4f} frac+={s['overall_frac_positive']:.3f} "
          f"frac>0.01={s['overall_frac_gt_0.01']:.3f} "
          f"range=[{s['overall_min_gain']:.3f},{s['overall_max_gain']:.3f}]")
    va = s["validity_audit"]
    print(f"validity: n={va['n']} mean_fwer={va['mean_familywise_false_cert']:.4f} "
          f"max={va['max_familywise_false_cert']:.4f} frac>delta={va['frac_above_delta']:.4f}")
    cs = sorted(s["cells"], key=lambda c: c["mean_gain"], reverse=True)
    for c in cs[:4]:
        print(f"  top: tau={c['tau']} J={c['J']} N={c['budget']} {c['traffic']}/{c['errors']} "
              f"mean={c['mean_gain']:.4f} W/T/L={c['wins']}/{c['ties']}/{c['losses']}")
    lo = min(s["cells"], key=lambda c: c["mean_gain"])
    print(f"  worst cell: tau={lo['tau']} J={lo['J']} N={lo['budget']} {lo['traffic']}/{lo['errors']} "
          f"mean={lo['mean_gain']:.4f}")
