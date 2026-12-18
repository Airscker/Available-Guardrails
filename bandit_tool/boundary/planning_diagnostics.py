"""Frozen intermediate objective comparison and exploratory saved-result audits."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.core import availability as power
from bandit_tool.synthetic import power_frontier as base
from bandit_tool.synthetic import granularity_scaling as gen
from bandit_tool.synthetic import selection_mechanism as mechanism
from bandit_tool import paths

ROOT = paths.ROOT
OUTPUT = paths.RESULTS / "planning_diagnostics"


def read(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                minimum=float(a.min()), maximum=float(a.max()),
                p05=float(np.quantile(a, .05)), p95=float(np.quantile(a, .95)),
                wins=int((a > 1e-12).sum()), losses=int((a < -1e-12).sum()),
                ties=int((np.abs(a) <= 1e-12).sum()))


def score_error_bound(estimated, starting, deployed):
    """Finite-pool diagnostic, not a confidence bound from estimated truth."""
    estimated, starting, deployed = map(np.asarray, (estimated, starting, deployed))
    if estimated.ndim != 1 or not (estimated.shape == starting.shape == deployed.shape):
        raise ValueError("scores must be aligned nonempty vectors")
    if not len(estimated) or not all(np.isfinite(x).all() for x in (estimated, starting, deployed)):
        raise ValueError("finite nonempty scores required")
    if np.any(deployed < starting - 1e-12):
        raise ValueError("sequence coverage must dominate its own starting coverage")
    chosen = int(np.argmax(estimated))
    error = np.max(np.abs(estimated - starting))
    expansion = np.max(deployed - starting)
    return float(deployed.max() - deployed[chosen]), float(2 * error + expansion)


def tables(counts, order, n_cert, tau, delta, units, integrated):
    """Same Jeffreys inputs and tie rules as the production projected planner."""
    k = len(order)
    values = np.full((k, k), -np.inf)
    starts = np.full((k, k), np.nan)
    powers = np.zeros((k, k))
    feasible = np.triu(np.ones((k, k), dtype=bool))
    cutoffs = power._passing_error_array(n_cert, 1 - tau, delta / units)
    cache = {}
    for a in range(k):
        segment = np.zeros_like(counts[0])
        for b in range(a, k):
            segment += counts[order[b]]
            ms = np.cumsum(segment.sum(axis=0)[::-1])[::-1]
            es = np.cumsum(segment[1, ::-1])[::-1]
            qs = ms / counts.sum()
            ns = np.floor(n_cert * qs).astype(int)
            rs = (es + .5) / (ms + 1)
            if integrated:
                vs = []
                for m, e, q, r in zip(ms, es, qs, rs):
                    key = (int(m), int(e))
                    if key not in cache:
                        cache[key] = power.integrated_start_coverage(
                            n_cert, q, r, tau, delta / units)
                    vs.append(cache[key])
                vs = np.asarray(vs)
            else:
                vs = qs * binom.cdf(cutoffs[ns], ns, rs)
            chosen = 0
            for t in range(1, len(gen.GRID)):
                if (vs[t] > vs[chosen] + 1e-15 or
                    (abs(vs[t] - vs[chosen]) <= 1e-15 and ns[t] > ns[chosen])):
                    chosen = t
            values[a, b] = vs[chosen]
            starts[a, b] = gen.GRID[chosen]
            powers[a, b] = vs[chosen] / qs[chosen] if qs[chosen] else 0.
    return values, starts, powers, feasible


def true_start(population, mapping, starts, n_cert, tau, delta):
    result = 0.
    for u, segment in enumerate(base._aggregate(population, np.asarray(mapping))):
        t = int(np.searchsorted(gen.GRID, starts[u]))
        q = float(segment[:, t:].sum())
        r = float(segment[1, t:].sum()) / q if q else 0.
        result += power.integrated_start_coverage(n_cert, q, r, tau, delta / len(starts))
    return result


def run_intermediate(smoke=False):
    rows = []
    started = time.monotonic()
    designs = list(itertools.product((8, 16), (400, 1200),
                                    ("balanced", "zipf"), ("strong", "weak")))
    if smoke:
        designs = designs[:1]
    for k, n, traffic, quality in designs:
        cell = dict(K=k, n=n, traffic=traffic, score=quality,
                    heterogeneity="heterogeneous", tau=.9, delta=.1)
        population = gen._population_probabilities(cell)
        for draw in range(1 if smoke else 5):
            seed = base._stable_seed("planning-diagnostics-20260908",
                                    "smoke" if smoke else "confirmation", cell, draw)
            rng = np.random.default_rng(seed)
            counts = rng.multinomial(n // 5, population.ravel()).reshape(population.shape)
            n_cert = n - n // 5
            certification = rng.multinomial(n_cert, population.ravel(),
                                            size=5 if smoke else 100).reshape((-1,) + population.shape)
            p, correct, score = base._counts_to_rows(counts)
            order = power.reliability_order(p, correct, score, np.arange(len(p)), np.arange(k))
            for units in (3, 5):
                setup = time.monotonic()
                power._passing_error_array(n_cert, .1, .1 / units)
                power._passing_error_array(n_cert, 1 - .9, .1 / units)
                setup_seconds = time.monotonic() - setup
                plans, times = {}, {}
                for name in (("projected", "integrated") if draw % 2 == 0
                             else ("integrated", "projected")):
                    began = time.monotonic()
                    if name == "projected":
                        table = power.plugin_segment_tables(
                            p, correct, score, np.arange(len(p)), order, n_cert,
                            .9, .1, units, gen.GRID)
                    else:
                        table = tables(counts, order, n_cert, .9, .1, units, True)
                    plan = power.optimize_partition(order, *table, units, k)
                    times[name] = time.monotonic() - began
                    plans[name] = (np.asarray(plan.mapping), plan.starts, plan.projected_coverage)
                m = base._balanced_support_mapping(order, counts.sum(axis=(1, 2)), units)
                plans["support"] = (m, base._best_starts(counts, m, n_cert, .9, .1), None)
                outcomes = {}
                for name, (mapping, starts, value) in plans.items():
                    coverage, violations = mechanism.evaluate_many(
                        mapping, starts, certification, population, .9, .1)
                    outcomes[name] = dict(mapping=mapping.tolist(), starts=list(starts),
                                          estimated_objective=value,
                                          true_start=true_start(population, mapping, starts, n_cert, .9, .1),
                                          coverage=coverage.tolist(),
                                          false_certification=violations.astype(int).tolist())
                rows.append(dict(cell=cell, draw=draw, units=units, seed=seed,
                                 planning_counts=counts.tolist(), order=order.tolist(),
                                 certification_counts=certification.tolist(),
                                 planning_seconds=times, cutoff_setup_seconds=setup_seconds,
                                 methods=outcomes))
                if time.monotonic() - started > 900:
                    raise TimeoutError("frozen 15-minute limit exceeded; no complete aggregate")
    return rows


def intermediate_summary(rows):
    conditions, plan_effects = [], []
    keys = sorted({json.dumps(r["cell"], sort_keys=True) for r in rows})
    for key in keys:
        selected = [r for r in rows if json.dumps(r["cell"], sort_keys=True) == key]
        for j in (3, 5):
            part = [r for r in selected if r["units"] == j]
            effects = [np.mean(r["methods"]["integrated"]["coverage"]) -
                       np.mean(r["methods"]["projected"]["coverage"]) for r in part]
            conditions.append(dict(cell=json.loads(key), units=j, **summary(effects),
                                   monte_carlo_se=float(np.std(effects, ddof=1) / np.sqrt(len(effects)))
                                   if len(effects) > 1 else None))
        for draw in sorted({r["draw"] for r in selected}):
            part = [r for r in selected if r["draw"] == draw]
            plan_effects.append(float(np.mean([
                np.mean(r["methods"]["integrated"]["coverage"]) -
                np.mean(r["methods"]["projected"]["coverage"]) for r in part])))
    # Fixed-design SE: independent plans within each setting, paired J averaged first.
    variance = 0.
    for key in keys:
        selected = [r for r in rows if json.dumps(r["cell"], sort_keys=True) == key]
        effects = [np.mean([np.mean(r["methods"]["integrated"]["coverage"]) -
                           np.mean(r["methods"]["projected"]["coverage"])
                           for r in selected if r["draw"] == draw])
                   for draw in sorted({r["draw"] for r in selected})]
        if len(effects) > 1:
            variance += np.var(effects, ddof=1) / len(effects) / len(keys) ** 2
    decision_changes = sum(
        (r["methods"]["integrated"]["mapping"], r["methods"]["integrated"]["starts"]) !=
        (r["methods"]["projected"]["mapping"], r["methods"]["projected"]["starts"])
        for r in rows)
    return dict(conditions=conditions, plan_effects=plan_effects,
                overall=summary(plan_effects), fixed_design_monte_carlo_se=float(np.sqrt(variance)),
                decision_changes=decision_changes, decisions=len(rows),
                means={name: float(np.mean([np.mean(r["methods"][name]["coverage"]) for r in rows]))
                       for name in ("projected", "integrated", "support")},
                mean_planning_seconds={name: float(np.mean([r["planning_seconds"][name] for r in rows]))
                                       for name in ("projected", "integrated")},
                mean_true_start={name: float(np.mean([r["methods"][name]["true_start"] for r in rows]))
                                 for name in ("projected", "integrated")},
                max_condition_false_rate={name: max(np.mean([
                    np.mean(r["methods"][name]["false_certification"]) for r in rows
                    if r["cell"] == c["cell"] and r["units"] == c["units"]]) for c in conditions)
                    for name in ("projected", "integrated", "support")})


def saved_diagnostics():
    synth = paths.RESULTS / "selection_mechanism"
    aggregate = read(synth / "aggregate.json.gz")
    contrast = "heldout_all_minus_heldout_random5"
    mechanism_rows = []
    inputs = {str((synth / "aggregate.json.gz").relative_to(ROOT)): digest(synth / "aggregate.json.gz")}
    for filename, expected in aggregate["metadata"]["raw_sha256"].items():
        path = synth / filename
        if digest(path) != expected:
            raise AssertionError(path)
        inputs[str(path.relative_to(ROOT))] = expected
        payload = read(path)
        for r in payload["rows"]:
            truth = np.asarray(r["population_start_values"])
            for name, score_key in (("construction_select", "construction_scores"),
                                    ("heldout_all", "selection_scores")):
                chosen = r["choices"][name]
                mechanism_rows.append(dict(cell=payload["cell"], draw=r["draw"], units=r["units"],
                    method=name, selected_score_error=float(r[score_key][chosen] - truth[chosen]),
                    starting_regret=float(truth.max() - truth[chosen])))
    from bandit_tool.intent import power_frontier as real
    real_root = paths.RESULTS / "constrained_replay"
    real_aggregate = read(real_root / "aggregate.json.gz")
    semantic_rows = []
    for spec_summary in real_aggregate["summaries"]:
        spec = spec_summary["spec"]
        if not spec["semantic"]:
            continue
        path = real_root / (spec["name"] + ".json.gz")
        inputs[str(path.relative_to(ROOT))] = digest(path)
        saved = read(path)
        trace = Path(spec["trace"])
        if not trace.is_absolute():
            trace = ROOT / trace
        semantic = real._hwu_scenarios(real._trace_class_names(trace))
        for row in saved["rows"]:
            for name in ("support", "direct", "heldout_all", "heldout_random5"):
                choice = row["choices"][name]
                mapping = row["maps"][choice]
                unit_scenarios = [{semantic[g] for g, u in enumerate(mapping) if u == j}
                                  for j in range(spec["units"])]
                if not all(len(s) == 1 for s in unit_scenarios):
                    raise AssertionError("scenario boundary violated")
                outcome = row["refitted_outcomes"][choice]
                available = set()
                for c in outcome["certificates"]:
                    if c["threshold"] is not None:
                        available.update(unit_scenarios[c["unit"]])
                semantic_rows.append(dict(architecture=spec["architecture"], model_seed=spec["model_seed"],
                                          units=spec["units"], resplit=row["resplit"], method=name,
                                          coverage=outcome["iid_eval_mixture"]["coverage"],
                                          available_scenarios=len(available)))
    return dict(inputs=inputs, mechanism_rows=mechanism_rows, semantic_rows=semantic_rows,
                mechanism_means={name: {metric: float(np.mean([r[metric] for r in mechanism_rows if r["method"] == name]))
                    for metric in ("selected_score_error", "starting_regret")}
                    for name in ("construction_select", "heldout_all")},
                strata={factor: {value: effects[contrast] for value, effects in groups.items()}
                        for factor, groups in aggregate["strata"].items()},
                condition_effects=[dict(cell=c["cell"], units=c["units"], **c["effects"][contrast])
                                   for c in aggregate["conditions"]],
                semantic_means=[dict(architecture=arch, units=j, method=name,
                    **{metric: float(np.mean([r[metric] for r in semantic_rows
                         if (r["architecture"], r["units"], r["method"]) == (arch, j, name)]))
                       for metric in ("coverage", "available_scenarios")})
                    for arch, j, name in itertools.product(("deberta", "distilroberta"), (21, 34),
                                       ("support", "direct", "heldout_all", "heldout_random5"))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    rows = run_intermediate(args.smoke)
    with gzip.open(args.output / "intermediate_raw.json.gz", "wt") as f:
        json.dump(rows, f, sort_keys=True)
    saved = {} if args.smoke else saved_diagnostics()
    with gzip.open(args.output / "saved_diagnostics.json.gz", "wt") as f:
        json.dump(saved, f, sort_keys=True)
    result = dict(study="planning accuracy and operational interpretation", smoke=args.smoke,
                  intermediate=intermediate_summary(rows),
                  metadata=dict(wall_seconds=time.monotonic() - began, python=platform.python_version(),
                      source_revision=mechanism.source_revision(),
                      source_sha256={str(p.relative_to(ROOT)): digest(p)
                          for p in (Path(__file__), Path(power.__file__), Path(base.__file__),
                                    Path(gen.__file__), Path(mechanism.__file__), ROOT / "uv.lock")},
                      raw_sha256={p.name: digest(p) for p in args.output.glob("*.json.gz")}))
    with (args.output / "aggregate.json").open("w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps({k:v for k,v in result["intermediate"].items()
                      if k not in ("conditions", "plan_effects")}, indent=2))


if __name__ == "__main__":
    main()
