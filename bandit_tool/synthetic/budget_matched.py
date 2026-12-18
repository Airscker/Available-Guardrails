"""Familywise-level allocation under a matched label budget and sharper procedures.

The paper's deployable allocation study drew a planning sample as large as the
certification sample.  This study asks whether the gain survives a matched total
label budget and a less conservative familywise procedure.  This study repeats
the same factorial of truths with:

* planning sample size equal to the certification size (the paper's setting) or
  one quarter of it, so planning is 20% of all labels;
* Jeffreys plug-in or posterior-predictive availability for the allocation;
* three valid procedures for certifying the frozen units: Bonferroni, weighted
  Sidak, and weighted Holm (a graphical procedure whose rejected units pass their
  level to the others in proportion to their initial levels).

All arms of one truth share the same planning sample and the same Monte Carlo
certification draws, so differences are paired.  A validity audit injects unsafe
units and estimates each procedure's familywise false-certification rate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.core import boundary_planning as rp
from bandit_tool.synthetic.budget_estimators import draw_errors, draw_traffic
from bandit_tool import paths

OUTPUT = paths.RESULTS / "budget_matched"
SEED = 20261106
DELTA = 0.10
TRUTHS = 60
STEPS = 100
DRAWS = 400
TAUS = (0.80, 0.90)
JS = (3, 5, 8)
BUDGETS = (800, 3200)
TRAFFIC = ("balanced", "zipf")
ERRORS = ("homogeneous", "heterogeneous")
PLAN_FRACTIONS = (1.0, 0.25)
RULES = ("jeffreys", "predictive")
PROCEDURES = ("bonferroni", "sidak", "holm")


def unit_values(m, e, n_plan, n_cert, tau, levels, rule):
    q = np.where(m > 0, m / n_plan, 1.0 / n_plan)
    n = np.floor(n_cert * q).astype(int)
    cut = rp.cutoff_table(int(n_cert), 1.0 - tau, levels)[n]
    return q[:, None] * rp.availability(n, m, e, cut, rule)


def certify_draws(p, levels, procedure, delta=DELTA):
    """p: [D, J] p-values; returns [D, J] certification indicators."""
    levels = np.asarray(levels, dtype=float)
    if procedure == "bonferroni":
        return p <= levels[None, :]
    if procedure == "sidak":
        return p <= (1.0 - (1.0 - delta) ** (levels / delta))[None, :]
    if procedure != "holm":
        raise ValueError(procedure)
    D, J = p.shape
    w0 = levels / delta
    w = np.broadcast_to(w0, (D, J)).copy()
    done = np.zeros((D, J), dtype=bool)
    while True:
        newly = (~done) & (p <= delta * w)
        if not newly.any():
            break
        for j in range(J):
            rows = np.flatnonzero(newly[:, j])
            if not len(rows):
                continue
            done[rows, j] = True
            rest = ~done[rows]
            share = np.where(rest, w0[None, :], 0.0)
            tot = share.sum(axis=1, keepdims=True)
            uniform = rest / np.maximum(rest.sum(axis=1, keepdims=True), 1)
            share = np.where(tot > 0, share / np.maximum(tot, 1e-300), uniform)
            w[rows] += w[rows, j][:, None] * share
            w[rows, j] = 0.0
            newly[rows] &= ~done[rows]
    return done


def simulate(q, r, n_cert, tau, rng, draws=DRAWS):
    """Paired certification draws: per-unit p-values of the exact test."""
    n = rng.multinomial(n_cert, q, size=draws)
    e = rng.binomial(n, np.clip(r, 0, 1))
    p = np.where(n > 0, binom.cdf(e, np.maximum(n, 1), 1.0 - tau), 1.0)
    p = np.where(e >= n, 1.0, p)
    return p


def run():
    rng = np.random.default_rng(SEED)
    levels = tuple(np.arange(STEPS + 1) * (DELTA / STEPS))
    rows = []
    for tau in TAUS:
        alpha = 1.0 - tau
        for J in JS:
            for N in BUDGETS:
                for traffic in TRAFFIC:
                    for kind in ERRORS:
                        for truth in range(TRUTHS):
                            q = draw_traffic(rng, J, traffic)
                            r = draw_errors(rng, J, alpha, kind)
                            p = simulate(q, r, N, tau, rng)
                            equal = np.full(J, DELTA / J)
                            row = dict(tau=tau, J=J, N=N, traffic=traffic, errors=kind, truth=truth, arms={})
                            for proc in PROCEDURES:
                                row["arms"][f"equal|{proc}"] = float((certify_draws(p, equal, proc) * q).sum(1).mean())
                            for frac in PLAN_FRACTIONS:
                                n_plan = int(round(frac * N))
                                m = rng.binomial(n_plan, q)
                                e = rng.binomial(m, np.clip(r, 0, 1))
                                for rule in RULES:
                                    V = unit_values(m, e, n_plan, N, tau, levels, rule)
                                    gamma = np.array([levels[k] for k in rp.allocate_levels(V)])
                                    for proc in PROCEDURES:
                                        cov = (certify_draws(p, gamma, proc) * q).sum(1).mean()
                                        row["arms"][f"alloc|{frac}|{rule}|{proc}"] = float(cov)
                            rows.append(row)
    return rows


def audit(rng, configs=600, draws=4000):
    """Familywise false certification with unsafe units, for every procedure."""
    levels = tuple(np.arange(STEPS + 1) * (DELTA / STEPS))
    out = {proc: [] for proc in PROCEDURES}
    for c in range(configs):
        tau = TAUS[c % 2]
        alpha = 1 - tau
        J = int(rng.integers(3, 9))
        q = rng.dirichlet(np.full(J, 2.0))
        unsafe = rng.random(J) < 0.5
        if not unsafe.any():
            unsafe[rng.integers(J)] = True
        r = np.where(unsafe, np.clip(alpha + rng.uniform(0.0, 0.05, J), 0, 0.99),
                     alpha * rng.uniform(0.2, 0.9, J))
        N = int(rng.choice(BUDGETS))
        m = rng.binomial(N // 4, q)
        e = rng.binomial(m, r)
        gamma = np.array([levels[k] for k in rp.allocate_levels(
            unit_values(m, e, N // 4, N, tau, levels, "predictive"))])
        p = simulate(q, r, N, tau, rng, draws)
        for proc in PROCEDURES:
            for lv in (gamma, np.full(J, DELTA / J)):
                cert = certify_draws(p, lv, proc)
                out[proc].append(float((cert & unsafe[None, :]).any(axis=1).mean()))
    return {proc: dict(mean=float(np.mean(v)), max=float(np.max(v)), n=len(v),
                       frac_above_delta_plus_3se=float(np.mean(np.array(v) > DELTA + 3 * np.sqrt(DELTA * (1 - DELTA) / draws))))
            for proc, v in out.items()}


def summarize(rows):
    keys = rows[0]["arms"].keys()
    summary = {}
    for proc in PROCEDURES:
        base = np.array([r["arms"][f"equal|{proc}"] for r in rows])
        summary[f"equal|{proc}"] = dict(mean_coverage=float(base.mean()))
        for k in keys:
            if k.startswith("alloc") and k.endswith("|" + proc):
                g = np.array([r["arms"][k] for r in rows]) - base
                summary[k + " minus equal"] = dict(mean=float(g.mean()), median=float(np.median(g)),
                                                   frac_positive=float(np.mean(g > 1e-9)),
                                                   p05=float(np.quantile(g, .05)), p95=float(np.quantile(g, .95)))
    holm_vs_bonf = np.array([r["arms"]["equal|holm"] - r["arms"]["equal|bonferroni"] for r in rows])
    summary["equal holm minus equal bonferroni"] = dict(mean=float(holm_vs_bonf.mean()),
                                                        median=float(np.median(holm_vs_bonf)))
    return summary


def main():
    started = time.monotonic()
    rows = run()
    validity = audit(np.random.default_rng(SEED + 1))
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "rows.json").write_text(json.dumps(rows))
    result = dict(study="matched-budget familywise allocation with sharper procedures",
                  design=dict(seed=SEED, delta=DELTA, truths_per_cell=TRUTHS, steps=STEPS, draws=DRAWS,
                              plan_fractions=PLAN_FRACTIONS, rules=RULES, procedures=PROCEDURES),
                  summary=summarize(rows), validity_audit=validity,
                  wall_seconds=time.monotonic() - started)
    (OUTPUT / "aggregate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=1)[:4000])
    print(json.dumps(validity, indent=1))


if __name__ == "__main__":
    main()
