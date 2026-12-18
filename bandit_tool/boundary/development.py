"""Development study on the previously inspected HWU traces (exploratory).

Part A replays the published scenario-preserving HWU candidate maps exactly and
asks two questions on them:

* allocation versus grouping: hybrid maps that take the number of units per
  scenario from one planner and the within-scenario grouping from another, plus
  a simple "smallest scenarios first" allocation rule;
* sharper familywise procedures: Sidak, graphical level recycling, and
  start-only weighted Holm, against the paper's Bonferroni fixed sequence.

Part B runs, on HWU, the exact protocol later frozen for untouched data:
support balancing, the smallest-first rule, the direct availability planner,
familywise-level allocation on a frozen support map, joint partition and level
planning, a scenario-balanced objective, and posterior-predictive planning.  It
also records how well the planning objective predicts realized coverage.

HWU traces were inspected while writing the paper, so every result here is
development evidence, not confirmation.
"""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bandit_tool.intent import cross_validated_power as cv
from bandit_tool.intent import power_frontier as base
from bandit_tool.core import availability as frontier
from bandit_tool.core import boundary_planning as rp
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths

ROOT = paths.ROOT
REPLAY = paths.RESULTS / "constrained_replay"
OUTPUT = paths.RESULTS / "boundary_development"
TAU, DELTA = 0.9, 0.1
PROCEDURES = ("bonferroni", "sidak", "graph", "holm_start")
LEVEL_STEPS_PER_UNIT = 4
POSTERIOR_DRAWS = 2000


def _read(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def _trace(spec):
    trace = Path(spec["trace"])
    return trace if trace.is_absolute() else ROOT / trace


def _run_all_procedures(ds, correct, score, rows_cert, rows_iid, mapping, starts, levels, semantic):
    chains = rp.unit_chains(ds.predictions, correct, score, rows_cert, mapping, starts, TAU)
    out = {}
    for proc in PROCEDURES:
        cert = rp.certify(chains, levels, DELTA, proc)
        out[proc] = rp.evaluate(ds.predictions, correct, score, rows_iid, mapping, cert, semantic)
    # Start-only realized coverage under the paper's procedure, for calibration.
    start_cert = [int(c[0][0]) if c[1][0] <= levels[u] else None for u, c in enumerate(chains)]
    out["start_only_bonferroni_realized"] = rp.evaluate(
        ds.predictions, correct, score, rows_iid, mapping, start_cert)["coverage"]
    return out


# ---------------------------------------------------------------------------
# Part A: exact replay of the published candidate maps
# ---------------------------------------------------------------------------

def part_a(name):
    saved = _read(REPLAY / f"{name}.json.gz")
    spec = saved["spec"]
    trace = _trace(spec)
    ds = load_trace_dataset(trace, name=spec["name"])
    correct = ds.labels == ds.predictions
    semantic = base._hwu_scenarios(base._trace_class_names(trace))
    names = sorted(set(semantic))
    evaluation = np.flatnonzero(ds.split == "eval")
    units = spec["units"]
    groups = np.arange(int(ds.predictions.max()) + 1)
    base.TAU = TAU
    records = []
    for row in saved["rows"]:
        split = row["resplit"]
        shuffled = np.random.default_rng(split).permutation(evaluation)
        planning = shuffled[: len(shuffled) // 5]
        certification = shuffled[len(shuffled) // 5: int(0.8 * len(shuffled))]
        iid = shuffled[int(0.8 * len(shuffled)):]
        n_cert = len(certification)
        construction, _ = cv._split_planning(planning, "mechanism-real", spec["name"], split)
        cs = base.allocation._fit_score(ds, construction, "qhat")
        fs = base.allocation._fit_score(ds, planning, "qhat")
        reliability = frontier.reliability_order(ds.predictions, correct, cs, construction, groups)
        order = rp.constrained_order(reliability, semantic)
        blocks = rp.scenario_blocks(order, semantic)
        support = np.array([np.sum(ds.predictions[construction] == g) for g in groups])
        support_by_scenario = {s: float(support[order[lo:hi]].sum()) for s, (lo, hi) in blocks.items()}
        mg, eg = rp.group_threshold_counts(ds.predictions, correct, cs, construction, groups)
        tables = rp.segment_tables(mg, eg, len(construction), order, n_cert, TAU, (DELTA / units,),
                                   semantic=semantic)
        maps = {"support": np.array(row["maps"][0]), "direct": np.array(row["maps"][2]),
                "heldout_all": np.array(row["maps"][row["choices"]["heldout_all"]]),
                "heldout_random5": np.array(row["maps"][row["choices"]["heldout_random5"]])}
        counts = {k: rp.counts_of_map(maps[k], semantic, names) for k in ("support", "direct")}
        smallest = rp.allocate_counts(blocks, support_by_scenario, units, "smallest")
        rebuilt_support = rp.map_from_counts(order, blocks, rp.allocate_counts(
            blocks, support_by_scenario, units, "support"), support, len(groups), "support")
        if not np.array_equal(rebuilt_support, maps["support"]):
            raise AssertionError("support baseline not reproduced")
        maps["direct_counts_support_grouping"] = rp.map_from_counts(
            order, blocks, counts["direct"], support, len(groups), "support")
        maps["support_counts_dp_grouping"] = rp.map_from_counts(
            order, blocks, counts["support"], support, len(groups), "dp", tables)
        maps["smallest_counts_support_grouping"] = rp.map_from_counts(
            order, blocks, smallest, support, len(groups), "support")
        maps["smallest_counts_dp_grouping"] = rp.map_from_counts(
            order, blocks, smallest, support, len(groups), "dp", tables)
        results = {}
        for key, mapping in maps.items():
            assert all(len({semantic[g] for g in np.flatnonzero(mapping == u)}) == 1 for u in range(units))
            starts = base._best_starts(ds, planning, fs, mapping, n_cert)
            results[key] = _run_all_procedures(ds, correct, fs, certification, iid, mapping, starts,
                                               np.full(units, DELTA / units), semantic)
            results[key]["singleton_traffic_share"] = float(np.mean([
                np.sum(mapping == mapping[p]) == 1 for p in ds.predictions[iid] if p >= 0]))
        for key, idx in (("support", 0), ("direct", 2)):
            published = row["refitted_outcomes"][idx]["iid_eval_mixture"]["coverage"]
            if abs(results[key]["bonferroni"]["coverage"] - published) > 1e-12:
                raise AssertionError(f"{key} coverage not reproduced")
        records.append({"resplit": split, "counts": {k: counts[k] for k in counts} | {"smallest": smallest},
                        "results": results})
    return {"part": "A", "spec": spec, "records": records}


# ---------------------------------------------------------------------------
# Part B: the frozen prospective protocol, run on HWU as development data
# ---------------------------------------------------------------------------

def posterior_lower_quantile(m_unit, e_unit, n_plan, n_cert, levels, starts_idx, rng, quantile=0.1):
    """Posterior-predictive lower quantile of planned start coverage."""
    draws = np.zeros(POSTERIOR_DRAWS)
    for u, (lev, t) in enumerate(zip(levels, starts_idx)):
        m, e = int(m_unit[u, t]), int(e_unit[u, t])
        q = m / n_plan
        n = int(np.floor(n_cert * q))
        if n <= 0 or lev <= 0:
            continue
        cut = frontier._passing_error_array(int(n_cert), 1 - TAU, float(lev))[n]
        if cut < 0:
            continue
        r = rng.beta(e + 0.5, m - e + 0.5, size=POSTERIOR_DRAWS)
        from scipy.stats import binom
        pi = binom.cdf(cut, n, r)
        draws += q * (rng.random(POSTERIOR_DRAWS) < pi)
    return float(np.quantile(draws, quantile)), float(draws.mean())


def plan_arms(ds, correct, score, planning, n_cert, units, semantic, groups):
    """All planning arms of the frozen protocol; planning data only."""
    names = sorted(set(semantic))
    reliability = frontier.reliability_order(ds.predictions, correct, score, planning, groups)
    order = rp.constrained_order(reliability, semantic)
    blocks = rp.scenario_blocks(order, semantic)
    support = np.array([np.sum(ds.predictions[planning] == g) for g in groups])
    support_by_scenario = {s: float(support[order[lo:hi]].sum()) for s, (lo, hi) in blocks.items()}
    mg, eg = rp.group_threshold_counts(ds.predictions, correct, score, planning, groups)
    n_plan = len(planning)
    G = LEVEL_STEPS_PER_UNIT * units
    levels = tuple(np.arange(G + 1) * (DELTA / G))
    eq = LEVEL_STEPS_PER_UNIT  # grid index of the equal level delta / units
    share = {s: max(support_by_scenario[s], 1.0) / n_plan for s in names}
    weights = {s: 1.0 / (len(names) * share[s]) for s in names}
    tables = {rule: rp.segment_tables(mg, eg, n_plan, order, n_cert, TAU, levels, semantic=semantic, rule=rule)
              for rule in ("jeffreys", "predictive")}
    balanced = rp.segment_tables(mg, eg, n_plan, order, n_cert, TAU, (DELTA / units,), semantic=semantic,
                                 scenario_weight=weights)
    arms = {}

    def frozen(mapping, rule="jeffreys", allocate=False):
        values, starts = rp.unit_value_table(mg, eg, n_plan, mapping, n_cert, TAU, levels, rule)
        lev_idx = rp.allocate_levels(values) if allocate else [eq] * units
        return dict(mapping=mapping, starts=tuple(float(starts[u, l]) for u, l in enumerate(lev_idx)),
                    levels=np.array([levels[l] for l in lev_idx]),
                    projected=float(sum(values[u, l] for u, l in enumerate(lev_idx))))

    support_map = rp.map_from_counts(order, blocks, rp.allocate_counts(blocks, support_by_scenario, units, "support"),
                                     support, len(groups), "support")
    smallest_map = rp.map_from_counts(order, blocks, rp.allocate_counts(blocks, support_by_scenario, units, "smallest"),
                                      support, len(groups), "support")
    arms["support"] = frozen(support_map)
    arms["smallest_first"] = frozen(smallest_map)
    for rule in ("jeffreys", "predictive"):
        # Equal-level direct planner: single-level DP at delta / units.
        single = rp.SegmentTables(order=order, segments=tables[rule].segments, index=tables[rule].index,
                                  values=tables[rule].values[:, [eq]], starts=tables[rule].starts[:, [eq]],
                                  projected_n=tables[rule].projected_n[:, [eq]],
                                  raw_values=tables[rule].raw_values[:, [eq]], levels=(levels[eq],),
                                  weights=tables[rule].weights)
        direct_map = rp.segments_to_map(single, rp.dp_partition(single, units), len(groups))
        suffix = "" if rule == "jeffreys" else "_predictive"
        arms["direct" + suffix] = frozen(direct_map, rule)
        arms["support_budget" + suffix] = frozen(support_map, rule, allocate=True)
        arms["direct_then_budget" + suffix] = frozen(direct_map, rule, allocate=True)
        segs, lev_idx = rp.dp_joint(tables[rule], units)
        joint_map = rp.segments_to_map(tables[rule], segs, len(groups))
        values, starts = rp.unit_value_table(mg, eg, n_plan, joint_map, n_cert, TAU, levels, rule)
        arms["joint" + suffix] = dict(mapping=joint_map,
                                      starts=tuple(float(starts[u, l]) for u, l in enumerate(lev_idx)),
                                      levels=np.array([levels[l] for l in lev_idx]),
                                      projected=float(sum(values[u, l] for u, l in enumerate(lev_idx))))
    balanced_map = rp.segments_to_map(balanced, rp.dp_partition(balanced, units), len(groups))
    arms["direct_scenario_balanced"] = frozen(balanced_map)
    for arm in arms.values():
        if not all(len({semantic[g] for g in np.flatnonzero(arm["mapping"] == u)}) == 1 for u in range(units)):
            raise AssertionError("scenario boundary violated")
        if arm["levels"].sum() > DELTA + 1e-12:
            raise AssertionError("familywise budget exceeded")
    return arms, mg, eg


def crossfit_planning_score(ds, planning, seed_parts, folds=5):
    """Out-of-fold planning scores, so planning statistics never see their own labels.

    The correctness score uses per-class planning accuracy as a feature, so a
    score fit and evaluated on the same planning rows is optimistic.  Each
    planning row instead receives the score of a model fit on the other folds.
    The deployed score is still fit on all planning rows.
    """
    final = base.allocation._fit_score(ds, planning, "qhat")
    perm = np.random.default_rng(base._stable_seed(*seed_parts)).permutation(planning)
    plan_score = final.copy()
    for f in range(folds):
        held = perm[f::folds]
        train = np.setdiff1d(perm, held)
        plan_score[held] = base.allocation._fit_score(ds, train, "qhat")[held]
    return final, plan_score


MODES = ("in_sample", "crossfit")


def run_protocol(trace, name, semantic, units, resplits, seed_label, modes=MODES):
    ds = load_trace_dataset(trace, name=name)
    correct = ds.labels == ds.predictions
    groups = np.arange(int(ds.predictions.max()) + 1)
    evaluation = np.flatnonzero(ds.split == "eval")
    if len(evaluation) > 8000:
        evaluation = np.sort(np.random.default_rng(0).choice(evaluation, 8000, replace=False))
    records = []
    for split in resplits:
        shuffled = np.random.default_rng(split).permutation(evaluation)
        planning = shuffled[: len(shuffled) // 5]
        certification = shuffled[len(shuffled) // 5: int(0.8 * len(shuffled))]
        iid = shuffled[int(0.8 * len(shuffled)):]
        final, oof = crossfit_planning_score(ds, planning, (seed_label, name, split))
        record = {"resplit": int(split)}
        for mode in modes:
            record[mode] = _protocol_arms(ds, correct, final, final if mode == "in_sample" else oof,
                                          planning, certification, iid, units, semantic, groups,
                                          np.random.default_rng(base._stable_seed(seed_label, name, units, split, mode)))
        record["heldout_forecast"] = heldout_forecast(ds, correct, planning, certification, iid, units, semantic,
                                                      groups, (seed_label, name, split, "forecast"))
        records.append(record)
    return records


FORECAST_ARMS = ("support", "smallest_first", "direct_predictive", "joint_predictive")


def forecast_distribution(m, e, n_sel, n_cert, n_iid, levels, rng, draws=POSTERIOR_DRAWS):
    """Posterior-predictive distribution of IID start coverage from held-out counts."""
    total = np.zeros(draws)
    for mu, eu, lev in zip(m, e, levels):
        if lev <= 0:
            continue
        q = rng.beta(mu + 0.5, n_sel - mu + 0.5, size=draws)
        n = rng.binomial(n_cert, q)
        r = rng.beta(eu + 0.5, mu - eu + 0.5, size=draws)
        cut = frontier._passing_error_array(int(n_cert), 1 - TAU, float(lev))[n]
        from scipy.stats import binom
        pi = np.where((n > 0) & (cut >= 0), binom.cdf(np.maximum(cut, 0), np.maximum(n, 1), r), 0.0)
        share = rng.binomial(n_iid, q) / n_iid
        total += share * (rng.random(draws) < pi)
    return total


def heldout_forecast(ds, correct, planning, certification, iid, units, semantic, groups, seed_parts):
    """Plan on half of the planning data, forecast on the other half, then certify.

    This answers whether planned certified traffic can be a calibrated predictor
    of realized traffic: the forecast uses only planning labels the plan never saw.
    """
    construction, selection = cv._split_planning(planning, *seed_parts)
    final_c, oof_c = crossfit_planning_score(ds, construction, seed_parts)
    arms, _, _ = plan_arms(ds, correct, oof_c, construction, len(certification), units, semantic, groups)
    rng = np.random.default_rng(base._stable_seed(*seed_parts, "draws"))
    mu, eu = rp.group_threshold_counts(ds.predictions, correct, final_c, selection, groups)
    out = {}
    for key in FORECAST_ARMS:
        arm = arms[key]
        mapping = arm["mapping"]
        starts_idx = [int(np.searchsorted(rp.GRID, s - 1e-12)) for s in arm["starts"]]
        m_sel = [int(mu[mapping == u, t].sum()) for u, t in enumerate(starts_idx)]
        e_sel = [int(eu[mapping == u, t].sum()) for u, t in enumerate(starts_idx)]
        dist = forecast_distribution(m_sel, e_sel, len(selection), len(certification), len(iid), arm["levels"], rng)
        res = _run_all_procedures(ds, correct, final_c, certification, iid, mapping, arm["starts"], arm["levels"],
                                  semantic)
        out[key] = {"realized_start": res["start_only_bonferroni_realized"],
                    "realized_coverage": res["bonferroni"]["coverage"],
                    "forecast_mean": float(dist.mean()), "forecast_lower10": float(np.quantile(dist, 0.1)),
                    "forecast_lower05": float(np.quantile(dist, 0.05)),
                    "in_sample_projected": arm["projected"]}
    return out


def _protocol_arms(ds, correct, score, plan_score, planning, certification, iid, units, semantic, groups, rng):
        arms, _, _ = plan_arms(ds, correct, plan_score, planning, len(certification), units, semantic, groups)
        out = {}
        for key, arm in arms.items():
            res = _run_all_procedures(ds, correct, score, certification, iid, arm["mapping"], arm["starts"],
                                      arm["levels"], semantic)
            # Calibration of the planning objective (start thresholds only).
            mapping = arm["mapping"]
            mu, eu = rp.group_threshold_counts(ds.predictions, correct, plan_score, planning, groups)
            m_unit = np.stack([mu[mapping == u].sum(axis=0) for u in range(units)])
            e_unit = np.stack([eu[mapping == u].sum(axis=0) for u in range(units)])
            starts_idx = [int(np.searchsorted(rp.GRID, s - 1e-12)) for s in arm["starts"]]
            lower, mean_pp = posterior_lower_quantile(m_unit, e_unit, len(planning), len(certification),
                                                      arm["levels"], starts_idx, rng)
            res["projected"] = arm["projected"]
            res["posterior_mean_start"] = mean_pp
            res["posterior_lower10_start"] = lower
            res["abandoned_units"] = int(np.sum(arm["levels"] <= 0))
            res["map_sha"] = base.hashlib.sha256(np.asarray(mapping, dtype=np.int64).tobytes()).hexdigest()[:16]
            out[key] = res
        return out


def part_b(spec):
    trace = _trace(spec)
    semantic = base._hwu_scenarios(base._trace_class_names(trace))
    records = run_protocol(trace, spec["name"], semantic, spec["units"], range(30), "rebuttal-development")
    return {"part": "B", "spec": spec, "records": records}


def _task(job):
    kind, payload = job
    started = time.monotonic()
    result = part_a(payload) if kind == "A" else part_b(payload)
    result["wall_seconds"] = time.monotonic() - started
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    jobs = []
    for arch, root in cv.TRACE_ROOTS.items():
        for seed in range(5):
            for units in (21, 34):
                name = f"{arch}-hwu-{seed}-J{units}"
                jobs.append(("A", name))
                jobs.append(("B", dict(name=name, architecture=arch, model_seed=seed, units=units,
                                       trace=str((root / f"{arch}-hwu.model-seed-{seed}.jsonl").relative_to(ROOT)))))
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_task, jobs))
    args.output.mkdir(parents=True)
    for r in results:
        base._write(args.output / f"part{r['part']}-{r['spec']['name']}.json.gz", r)
    meta = {"study": "development on inspected HWU traces (exploratory)",
            "wall_seconds": time.monotonic() - began, "python": platform.python_version(),
            "source_sha256": {p: base._sha256(paths.PACKAGE / p) for p in
                              ("boundary/development.py", "core/boundary_planning.py", "core/availability.py")},
            "raw_sha256": {p.name: base._sha256(p) for p in sorted(args.output.glob("*.json.gz"))}}
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"jobs": len(jobs), "seconds": meta["wall_seconds"]}))


if __name__ == "__main__":
    main()
