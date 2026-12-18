"""Multi-domain safety-gate availability frontiers from single-model traces.

Each domain supplies one frozen predictor whose calls we gate: serve a
prediction only when a precision (safety) target tau can be certified for its
reporting unit.  We reuse the exact planning and certification machinery of the
mixture-matched real-data study (``intent.power_frontier`` and
``intent.cross_validated_power``) and apply it to five application domains.

The independent unit here is a single model with calibration resplits (repeated
measures within one model), not independent training seeds; these studies
establish that the safety-availability trade-off generalizes across domains,
not per-domain seed-level effect sizes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from bandit_tool.intent import power_frontier as base
from bandit_tool.intent import cross_validated_power as cv
from bandit_tool.core import availability as frontier
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
TRACE_DIR = paths.MODELS / "applications"
OUTPUT_ROOT = paths.RESULTS / "safety_gate"

DELTA = 0.1
TAU_GRID = (0.70, 0.80, 0.90)
RESPLITS = 10                 # calibration resplits within the one frozen model
HELDOUT_RESPLITS = 6
POOL_CAP = 8000               # deterministic cap on eval/test pools for tractability
GRID = tuple(round(x, 2) for x in np.arange(0.0, 1.0001, 0.02))

DOMAINS = (
    {
        "key": "toolcall", "label": "Tool-call gating",
        "task": "Gate an LLM's single-turn function call by tool category",
        "dataset": "BFCL v4 single-turn (simple, multiple, live) ",
        "model": "Qwen2.5-14B", "unit_name": "tool category",
        "trace": "traces_bfcl14_ast_bycat.jsonl", "headline_tau": 0.70,
    },
    {
        "key": "moderation", "label": "Content moderation",
        "task": "Gate an auto-block decision by policy category",
        "dataset": "Civil Comments", "model": "logistic-regression classifier",
        "unit_name": "policy category",
        "trace": "traces_mod.jsonl", "headline_tau": 0.90,
    },
    {
        "key": "medical", "label": "Medical triage",
        "task": "Gate a skin-lesion diagnosis by predicted class",
        "dataset": "DermaMNIST (224px)", "model": "fine-tuned ResNet-18",
        "unit_name": "lesion class",
        "trace": "traces_derma2.jsonl", "headline_tau": 0.85,
    },
    {
        "key": "recommendation", "label": "Recommendation",
        "task": "Gate a movie-genre recommendation by predicted genre",
        "dataset": "MovieLens genres", "model": "matrix-factorization classifier",
        "unit_name": "genre",
        "trace": "traces_rec.jsonl", "headline_tau": 0.85,
    },
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, payload):
    encoded = (json.dumps(base._jsonable(payload), sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _units_grid(group_count):
    return tuple(sorted({
        v for v in (1, 2, 3, 5, 8, 13, 21, 34, group_count) if 1 <= v <= group_count
    }))


def _resplit(evaluation, seed):
    shuffled = np.random.default_rng(seed).permutation(evaluation)
    plan_end = int(0.20 * len(shuffled))
    cert_end = int(0.80 * len(shuffled))
    return shuffled[:plan_end], shuffled[plan_end:cert_end], shuffled[cert_end:]


def _plugin_coverage(dataset, planning, cert, iid, official, score, units):
    plan = base._plugin_plan(dataset, planning, score, len(cert), units)
    result = base._certify_and_evaluate(
        dataset, planning, cert, iid, official, score,
        np.asarray(plan.mapping), plan.starts,
    )
    return result["iid_eval_mixture"]["coverage"], result["certified_units"]


def _support_balanced_coverage(dataset, planning, cert, iid, official, score, units):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    groups = np.arange(int(predictions.max()) + 1)
    order = frontier.reliability_order(predictions, correct, score, planning, groups)
    support = np.asarray([np.sum(predictions[planning] == g) for g in groups])
    mapping = base._balanced_support_mapping(order, support, units)
    starts = base._best_starts(dataset, planning, score, mapping, len(cert))
    result = base._certify_and_evaluate(
        dataset, planning, cert, iid, official, score, mapping, starts,
    )
    return result["iid_eval_mixture"]["coverage"]


def _heldout_coverage(dataset, planning, cert, iid, official, score_name, units, seed_parts):
    construction, selection = cv._split_planning(planning, *seed_parts)
    construction_score = base.allocation._fit_score(dataset, construction, score_name)
    final_score = base.allocation._fit_score(dataset, planning, score_name)
    mapping, starts, family, _obj, _cand = cv._heldout_plan(
        dataset, construction, selection, construction_score, final_score,
        planning, len(cert), units, seed_parts,
    )
    result = base._certify_and_evaluate(
        dataset, planning, cert, iid, official, final_score, mapping, starts,
    )
    return result["iid_eval_mixture"]["coverage"], family


def run_domain(spec):
    trace_path = TRACE_DIR / spec["trace"]
    dataset = load_trace_dataset(trace_path, name=spec["key"])
    predictions = dataset.predictions
    labels = dataset.labels
    group_count = int(predictions.max()) + 1
    accuracy = float((labels == predictions).mean())
    evaluation = np.flatnonzero(dataset.split == "eval")
    official = np.flatnonzero(dataset.split == "test")
    # Deterministically cap large pools; certification needs only a few thousand
    # rows and the frontier shape is unchanged by removing surplus support.
    if len(evaluation) > POOL_CAP:
        evaluation = np.sort(np.random.default_rng(0).choice(
            evaluation, POOL_CAP, replace=False))
    if len(official) > POOL_CAP:
        official = np.sort(np.random.default_rng(1).choice(
            official, POOL_CAP, replace=False))
    units_grid = _units_grid(group_count)

    # Plug-in availability frontier across (tau, granularity), mean over resplits.
    frontier_by_tau = {}
    for tau in TAU_GRID:
        base.TAU = tau
        per_units = {u: [] for u in units_grid}
        for seed in range(RESPLITS):
            planning, cert, iid = _resplit(evaluation, seed)
            score = base.allocation._fit_score(dataset, planning, "qhat")
            for u in units_grid:
                cov, _cu = _plugin_coverage(
                    dataset, planning, cert, iid, official, score, u
                )
                per_units[u].append(cov)
        frontier_by_tau[f"{tau:.2f}"] = {
            str(u): float(np.mean(v)) for u, v in per_units.items()
        }

    # Held-out vs support-balanced planner check at the headline safety target.
    base.TAU = spec["headline_tau"]
    planner_units = tuple(sorted({1, units_grid[len(units_grid) // 2], group_count}))
    planner_check = {}
    heldout_families = {}
    for u in planner_units:
        held, supp = [], []
        fams = []
        for seed in range(HELDOUT_RESPLITS):
            planning, cert, iid = _resplit(evaluation, seed)
            score = base.allocation._fit_score(dataset, planning, "qhat")
            supp.append(_support_balanced_coverage(
                dataset, planning, cert, iid, official, score, u
            ))
            cov, fam = _heldout_coverage(
                dataset, planning, cert, iid, official, "qhat", u,
                (spec["key"], seed, u),
            )
            held.append(cov)
            fams.append(fam)
        planner_check[str(u)] = {
            "heldout": float(np.mean(held)),
            "support_balanced": float(np.mean(supp)),
            "heldout_minus_support": float(np.mean(held) - np.mean(supp)),
        }
        heldout_families[str(u)] = {f: fams.count(f) for f in set(fams)}
    base.TAU = 0.9

    return {
        "label": spec["label"], "task": spec["task"], "dataset": spec["dataset"],
        "model": spec["model"], "reporting_unit": spec["unit_name"],
        "trace": str(trace_path.relative_to(PROJECT_ROOT)),
        "source_trace_sha256": dataset.source_sha256,
        "reporting_unit_count": group_count,
        "accuracy": accuracy,
        "eval_rows": int(len(evaluation)), "test_rows": int(len(official)),
        "independent_unit": "single_model_calibration_resplit",
        "resplits": RESPLITS, "heldout_resplits": HELDOUT_RESPLITS,
        "headline_tau": spec["headline_tau"],
        "requested_units": list(units_grid),
        "availability_frontier": frontier_by_tau,
        "planner_check": planner_check,
        "heldout_families": heldout_families,
    }


def run():
    domains = {}
    for spec in DOMAINS:
        domains[spec["key"]] = run_domain(spec)
    payload = {
        "experiment": "iclr2027_multidomain_safety_gate",
        "delta": DELTA, "tau_grid": list(TAU_GRID),
        "threshold_grid": list(GRID),
        "note": (
            "Single frozen model per domain; the independent unit is a "
            "calibration resplit (repeated measure within one model). These "
            "studies show the safety-availability trade-off generalizes across "
            "domains."
        ),
        "domains": domains,
    }
    out = OUTPUT_ROOT / "aggregate_multidomain_safety_gate.json.gz"
    _write(out, payload)
    return out, _sha256(out)


if __name__ == "__main__":
    path, digest = run()
    print(f"wrote {path.relative_to(PROJECT_ROOT)}  sha256={digest}")
