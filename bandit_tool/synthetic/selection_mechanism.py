"""Frozen matched-candidate mechanism study; never changes historical results."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bandit_tool.synthetic import granularity_scaling as gen
from bandit_tool.synthetic import power_frontier as base
from bandit_tool.synthetic import cross_validated_power as cv
from bandit_tool.core import availability as power
from bandit_tool import paths

ROOT = paths.ROOT
OUTPUT = paths.RESULTS / "selection_mechanism"
NAMESPACE = "objective-selection-20260908-confirmation"


def seed(*parts):
    return base._stable_seed(NAMESPACE, *parts)


def source_revision():
    process = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return process.stdout.strip() if process.returncode == 0 else "unavailable-in-source-archive"


def candidates(counts, n_cert, cell, units, draw):
    order = gen._rank_groups(counts)
    support = counts.sum(axis=(1, 2))
    plugin = base._plugin_plan(counts, n_cert, cell, units)
    maps = [base._balanced_support_mapping(order, support, units),
            base._equal_count_mapping(order, units), np.asarray(plugin.mapping)]
    for i in range(5):
        order = np.random.default_rng(seed(gen._cell_key(cell), draw, units, i)).permutation(cell["K"])
        maps.append(base._balanced_support_mapping(order, support, units))
    return [(m, base._best_starts(counts, m, n_cert, cell["tau"], cell["delta"])) for m in maps]


def evaluate_many(mapping, starts, certification, population, tau, delta):
    """Vectorized replay of the original first-failure certifier on paired draws."""
    units = int(mapping.max()) + 1
    n_cert = int(certification[0].sum())
    cutoffs = power._passing_error_array(n_cert, 1 - tau, delta / units)
    coverage = np.zeros(len(certification))
    false = np.zeros(len(certification), dtype=bool)
    for u in range(units):
        counts = certification[:, mapping == u].sum(axis=1)
        probs = population[mapping == u].sum(axis=0)
        ns = np.cumsum(counts.sum(axis=1)[:, ::-1], axis=1)[:, ::-1]
        es = np.cumsum(counts[:, 1, ::-1], axis=1)[:, ::-1]
        qs = np.cumsum(probs.sum(axis=0)[::-1])[::-1]
        rs = np.cumsum(probs[1, ::-1])[::-1] / np.maximum(qs, 1e-300)
        live = np.ones(len(certification), dtype=bool)
        chosen = np.full(len(certification), -1)
        start = int(np.searchsorted(gen.GRID, starts[u], side="left"))
        for t in range(start, -1, -1):
            live &= (ns[:, t] > 0) & (es[:, t] <= cutoffs[ns[:, t]])
            chosen[live] = t
        served = chosen >= 0
        coverage[served] += qs[chosen[served]]
        false[served] |= rs[chosen[served]] > 1 - tau + 1e-12
    return coverage, false


def first_best(values, indices=None):
    indices = list(range(len(values))) if indices is None else list(indices)
    best = indices[0]
    for i in indices[1:]:
        if values[i] > values[best] + 1e-12:
            best = i
    return best


def empirical_score(counts, mapping, starts, cell):
    value = 0.0
    for u, c in enumerate(base._aggregate(counts, mapping)):
        t = int(np.searchsorted(gen.GRID, starts[u]))
        m = int(c[:, t:].sum())
        e = int(c[1, t:].sum())
        if (e + .5) / (m + 1) <= 1 - cell["tau"]:
            value += m / counts.sum()
    return value


def run_cell(args):
    global NAMESPACE
    cell, draws, repeats, smoke = args
    if smoke:
        NAMESPACE = "objective-selection-20260908-smoke"
    began = time.monotonic()
    pop = gen._population_probabilities(cell)
    n_plan = cell["n"] // 5
    n_cert = cell["n"] - n_plan
    rows = []
    for draw in range(draws):
        rng = np.random.default_rng(seed(gen._cell_key(cell), draw, "data"))
        plan = rng.multinomial(n_plan, pop.ravel()).reshape(pop.shape)
        construction, selection = cv._split_counts(plan, seed(gen._cell_key(cell), draw, "split"))
        cert = rng.multinomial(n_cert, pop.ravel(), size=repeats).reshape((repeats,) + pop.shape)
        for units in (3, 8):
            pool = candidates(construction, n_cert, cell, units, draw)
            held = [cv._score_frozen_plan(selection, m, t, n_cert, cell) for m, t in pool]
            reused = [cv._score_frozen_plan(construction, m, t, n_cert, cell) for m, t in pool]
            empirical = [empirical_score(selection, m, t, cell) for m, t in pool]
            truth = []
            outcomes, refits, violations, refit_violations = [], [], [], []
            for m, t in pool:
                val = 0.0
                for u, p in enumerate(base._aggregate(pop, m)):
                    start = int(np.searchsorted(gen.GRID, t[u]))
                    q = float(p[:, start:].sum())
                    r = float(p[1, start:].sum()) / q if q else 0
                    val += power.integrated_start_coverage(n_cert, q, r, cell["tau"], cell["delta"] / units)
                truth.append(val)
                cov, fail = evaluate_many(m, t, cert, pop, cell["tau"], cell["delta"])
                outcomes.append(cov); violations.append(fail)
                starts = base._best_starts(plan, m, n_cert, cell["tau"], cell["delta"])
                cov, fail = evaluate_many(m, starts, cert, pop, cell["tau"], cell["delta"])
                refits.append(cov); refit_violations.append(fail)
            choices = {"support": 0, "direct": 2,
                       "construction_select": first_best(reused),
                       "heldout_all": first_best(held),
                       "heldout_random1": 3,
                       "heldout_random3": first_best(held, range(3, 6)),
                       "heldout_random5": first_best(held, range(3, 8)),
                       "empirical_select": first_best(empirical),
                       "population_start_selector": first_best(truth)}
            metrics = {name: {"coverage": outcomes[i].tolist(),
                              "false_certification": violations[i].astype(int).tolist()}
                       for name, i in choices.items()}
            for name, ids in (("uniform_all", range(8)), ("uniform_random", range(3, 8))):
                metrics[name] = {"coverage": np.mean([outcomes[i] for i in ids], axis=0).tolist(),
                                 "false_certification": np.mean([violations[i] for i in ids], axis=0).tolist()}
            for name in ("heldout_all", "heldout_random5", "support", "direct"):
                i = choices[name]
                metrics[name + "_refit"] = {"coverage": refits[i].tolist(),
                                              "false_certification": refit_violations[i].astype(int).tolist()}
            rows.append({"draw": draw, "units": units, "choices": choices,
                         "selection_scores": held, "construction_scores": reused,
                         "population_start_values": truth,
                         "maps": [m.tolist() for m, _ in pool],
                         "starts": [list(t) for _, t in pool], "methods": metrics})
    return {"cell": cell, "planning_draws": draws, "certification_draws": repeats,
            "rows": rows, "wall_seconds": time.monotonic() - began}


def summarize(payloads):
    contrasts = [("heldout_all", b) for b in ("heldout_random5", "uniform_all", "uniform_random", "construction_select", "empirical_select", "support", "direct")]
    contrasts += [("heldout_random5", "heldout_random1"), ("heldout_random5", "heldout_random3"),
                  ("heldout_all_refit", "heldout_all"), ("heldout_all_refit", "heldout_random5_refit")]
    cells = []
    for p in payloads:
        for u in (3, 8):
            rows = [r for r in p["rows"] if r["units"] == u]
            effects = {}
            for a, b in contrasts:
                ds = [np.mean(r["methods"][a]["coverage"]) - np.mean(r["methods"][b]["coverage"]) for r in rows]
                effects[a + "_minus_" + b] = {"mean": float(np.mean(ds)), "plan_sd": float(np.std(ds, ddof=1)),
                                             "monte_carlo_se": float(np.std(ds, ddof=1) / np.sqrt(len(ds))), "plan_effects": ds}
            cells.append({"cell": p["cell"], "units": u, "effects": effects})
    def describe(v):
        return {"mean": float(np.mean(v)), "median": float(np.median(v)),
                "p05": float(np.quantile(v, .05)), "p95": float(np.quantile(v, .95)),
                "min": float(np.min(v)), "max": float(np.max(v)),
                "wins": int(np.sum(np.asarray(v) > 1e-12)), "losses": int(np.sum(np.asarray(v) < -1e-12)),
                "ties": int(np.sum(np.abs(v) <= 1e-12))}
    summary = {key: describe([c["effects"][key]["mean"] for c in cells]) for key in cells[0]["effects"]}
    strata = {factor: {str(value): {key: describe([c["effects"][key]["mean"] for c in cells if c["cell"][factor] == value])
                       for key in summary} for value in sorted({c["cell"][factor] for c in cells})}
              for factor in ("K", "n", "score", "traffic", "heterogeneity")}
    return {"conditions": cells, "summary": summary, "strata": strata}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    cells = [dict(n=n, K=k, traffic=t, heterogeneity=h, score=s, tau=.9, delta=.1)
             for n, k, t, h, s in itertools.product((800, 3200), (12, 40), ("balanced", "zipf"),
                                                    ("homogeneous", "heterogeneous"), ("strong", "weak"))]
    output = a.output or (paths.RESULTS / "selection_mechanism_smoke" if a.smoke else OUTPUT)
    if output.exists():
        raise FileExistsError(f"Immutable output already exists: {output}")
    tasks = [(c, 2 if a.smoke else 20, 3 if a.smoke else 100, a.smoke) for c in (cells[:1] if a.smoke else cells)]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run_cell, tasks))
    output.mkdir(parents=True)
    for i, p in enumerate(results):
        base._write(output / f"cell-{i:03}.json.gz", p)
    aggregate = summarize(results)
    aggregate["metadata"] = {"source_revision": source_revision(),
                              "script_sha256": base._sha256(Path(__file__)),
                              "python": platform.python_version(), "wall_seconds": time.monotonic() - start,
                              "workers": a.workers, "smoke": a.smoke,
                              "raw_sha256": {p.name: base._sha256(p) for p in output.glob("cell-*.json.gz")}}
    base._write(output / "aggregate.json.gz", aggregate)
    print(json.dumps(aggregate["summary"], indent=2))


if __name__ == "__main__":
    main()
