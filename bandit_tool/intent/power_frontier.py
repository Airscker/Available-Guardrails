"""Mixture-matched real-data confirmation of power-aware reporting frontiers."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import binom

from bandit_tool.core import certifiers
from bandit_tool.core import label_allocation as allocation
from bandit_tool.core import availability as frontier
from bandit_tool.core.matched_certification import GRID
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
TRACE_ROOT = paths.MODELS / "deberta" / "traces"
DEFAULT_OUTPUT_ROOT = paths.RESULTS / "power_frontier_real"
DATASETS = ("banking", "clinc", "hwu")
ARCHITECTURES = {"deberta": TRACE_ROOT}
MODEL_SEEDS = tuple(range(5))
RESPLIT_SEEDS = tuple(range(30))
SCORES = ("qhat", "raw_confidence")
TAU = 0.9
DELTA = 0.1
RANDOM_GROUPINGS = 5
METHODS = (
    "power_plugin", "support_balanced", "equal_count", "random_grouping",
    "hierarchy_constrained",
)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write(path, payload):
    encoded = (json.dumps(_jsonable(payload), sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stable_seed(*parts):
    encoded = "::".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**63 - 1)


def _trace_class_names(path):
    names = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for key in ("true", "pred"):
                if row[key] not in {"__oos__", "__wrong__"}:
                    names.add(row[key])
    return tuple(sorted(names))


def _hwu_scenarios(class_names):
    compact = paths.DATA / "hwu_scenarios.json"
    if compact.is_file():
        mapping = json.loads(compact.read_text())
        return tuple(mapping[name] for name in class_names)
    mapping = {}
    with (paths.DATA / "hwu_raw.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            if row["scenario"] and row["intent"]:
                mapping[f'{row["scenario"]}_{row["intent"]}'] = row["scenario"]
    missing = sorted(set(class_names) - mapping.keys())
    if missing:
        raise ValueError(f"HWU scenario map missing classes: {missing[:5]}")
    return tuple(mapping[name] for name in class_names)


def requested_unit_grid(group_count):
    return tuple(sorted({
        value for value in (1, 2, 3, 5, 8, 13, 21, 34, group_count)
        if value <= group_count
    }))


def _equal_count_mapping(order, units):
    mapping = np.empty(len(order), dtype=int)
    for rank, group in enumerate(order):
        mapping[group] = min(units - 1, rank * units // len(order))
    return mapping


def _balanced_support_mapping(order, support, units):
    mapping = np.empty(len(order), dtype=int)
    cumulative = 0.0
    total = float(support.sum())
    for group in order:
        mapping[group] = min(units - 1, int(cumulative * units / max(total, 1.0)))
        cumulative += float(support[group])
    if len(np.unique(mapping)) != units:
        return _equal_count_mapping(order, units)
    return mapping


def _best_starts(dataset, planning, score, mapping, certification_size):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    units = int(mapping.max()) + 1
    level = DELTA / units
    starts = []
    for unit in range(units):
        unit_groups = np.flatnonzero(mapping == unit)
        group_mask = np.isin(predictions[planning], unit_groups)
        selected = np.asarray([
            group_mask & (score[planning] >= threshold) for threshold in GRID
        ])
        counts = selected.sum(axis=1)
        errors = np.asarray([
            int((~correct[planning][mask]).sum()) for mask in selected
        ])
        q = counts / len(planning)
        projected_n = np.floor(certification_size * q).astype(int)
        r = (errors + 0.5) / (counts + 1.0)
        cutoffs = frontier._passing_error_array(
            certification_size, 1.0 - TAU, level
        )
        cutoff = cutoffs[projected_n]
        availability = np.where(
            (projected_n > 0) & (cutoff >= 0),
            binom.cdf(np.maximum(cutoff, 0), projected_n, r),
            0.0,
        )
        objective = q * availability
        best = max(
            range(len(GRID)),
            key=lambda index: (objective[index], projected_n[index], -GRID[index]),
        )
        starts.append(float(GRID[best]))
    return tuple(starts)


def _plugin_plan(dataset, planning, score, certification_size, units, semantic=None):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    groups = np.arange(int(predictions.max()) + 1)
    reliability = frontier.reliability_order(
        predictions, correct, score, planning, groups
    )
    if semantic is None:
        order = reliability
        semantic_ordered = None
    else:
        rank = {int(group): position for position, group in enumerate(reliability)}
        order = np.asarray(sorted(
            groups, key=lambda group: (semantic[group], rank[int(group)])
        ))
        semantic_ordered = np.asarray(semantic, dtype=object)[order]
    tables = frontier.plugin_segment_tables(
        predictions, correct, score, planning, order, certification_size,
        TAU, DELTA, units, GRID, semantic_ordered,
    )
    return frontier.optimize_partition(
        order, *tables, units, len(groups)
    )


def _evaluate_distribution(dataset, indices, score, mapping, certificates):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    acted = np.zeros(len(indices), dtype=bool)
    certified_traffic = np.zeros(len(indices), dtype=bool)
    precisions = []
    for unit, certificate in enumerate(certificates):
        mask = np.isin(predictions[indices], np.flatnonzero(mapping == unit))
        threshold = certificate["threshold"]
        if threshold is None:
            continue
        certified_traffic |= mask
        unit_acted = mask & (score[indices] >= threshold)
        acted |= unit_acted
        if unit_acted.any():
            precisions.append(float(correct[indices][unit_acted].mean()))
    served = int(acted.sum())
    return {
        "coverage": served / len(indices),
        "served_count": served,
        "global_precision": float(correct[indices][acted].mean()) if served else None,
        "worst_available_unit_precision": min(precisions) if precisions else None,
        "certified_traffic_share": float(certified_traffic.mean()),
    }


def _certify_and_evaluate(
    dataset, planning, certification, iid_deployment, official_test,
    score, mapping, starts,
):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    unit_count = int(mapping.max()) + 1
    certificates = []
    for unit in range(unit_count):
        groups = np.flatnonzero(mapping == unit)
        cert_mask = np.isin(predictions[certification], groups)
        result = certifiers.fixed_sequence_from_start(
            starts[unit], score[certification][cert_mask],
            correct[certification][cert_mask], TAU, DELTA / unit_count,
            certifiers.cp_upper, grid=GRID,
        )
        certificates.append({
            "unit": unit,
            "threshold": result["threshold"],
            "selected_count": result["selected_count"],
            "error_count": result["error_count"],
            "tests_attempted": result["tests_attempted"],
        })
    certified_units = sum(row["threshold"] is not None for row in certificates)
    return {
        "requested_units": unit_count,
        "certified_units": certified_units,
        "certified": certified_units > 0,
        "iid_eval_mixture": _evaluate_distribution(
            dataset, iid_deployment, score, mapping, certificates
        ),
        "official_test_shifted_mixture": _evaluate_distribution(
            dataset, official_test, score, mapping, certificates
        ),
        "certificates": certificates,
    }


def _average_random(results):
    output = {
        "requested_units": results[0]["requested_units"],
        "certified_units": float(np.mean([row["certified_units"] for row in results])),
        "certified": float(np.mean([float(row["certified"]) for row in results])),
        "random_groupings": len(results),
    }
    for distribution in ("iid_eval_mixture", "official_test_shifted_mixture"):
        output[distribution] = {}
        for metric in (
            "coverage", "served_count", "global_precision",
            "worst_available_unit_precision", "certified_traffic_share",
        ):
            values = [row[distribution][metric] for row in results]
            usable = [float(value) for value in values if value is not None]
            output[distribution][metric] = float(np.mean(usable)) if usable else None
    return output


def _role_hash(dataset, indices):
    encoded = json.dumps(
        [dataset.record_ids[int(index)] for index in indices], separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_model(architecture, dataset_name, model_seed, trace_path):
    dataset = load_trace_dataset(
        trace_path, name=f"{architecture}-{dataset_name}-model-seed-{model_seed}"
    )
    class_names = _trace_class_names(trace_path)
    semantic = _hwu_scenarios(class_names) if dataset_name == "hwu" else None
    group_count = len(class_names)
    if group_count != int(dataset.predictions.max()) + 1:
        raise ValueError("trace class indexing is inconsistent with class names")
    evaluation = np.flatnonzero(dataset.split == "eval")
    official_test = np.flatnonzero(dataset.split == "test")
    rows = []
    for resplit_seed in RESPLIT_SEEDS:
        shuffled = np.random.default_rng(resplit_seed).permutation(evaluation)
        plan_end = int(0.20 * len(shuffled))
        cert_end = int(0.80 * len(shuffled))
        planning = shuffled[:plan_end]
        certification = shuffled[plan_end:cert_end]
        iid_deployment = shuffled[cert_end:]
        scores = {
            name: allocation._fit_score(dataset, planning, name) for name in SCORES
        }
        methods = {}
        correct = dataset.labels == dataset.predictions
        groups = np.arange(group_count)
        for score_name, score in scores.items():
            order = frontier.reliability_order(
                dataset.predictions, correct, score, planning, groups
            )
            support = np.asarray([
                np.sum(dataset.predictions[planning] == group) for group in groups
            ])
            for units in requested_unit_grid(group_count):
                plugin = _plugin_plan(
                    dataset, planning, score, len(certification), units
                )
                fixed_plans = {
                    "power_plugin": (np.asarray(plugin.mapping), plugin.starts),
                }
                support_mapping = _balanced_support_mapping(order, support, units)
                equal_mapping = _equal_count_mapping(order, units)
                fixed_plans["support_balanced"] = (
                    support_mapping,
                    _best_starts(dataset, planning, score, support_mapping, len(certification)),
                )
                fixed_plans["equal_count"] = (
                    equal_mapping,
                    _best_starts(dataset, planning, score, equal_mapping, len(certification)),
                )
                for method, (mapping, starts) in fixed_plans.items():
                    methods[f"{score_name}:{units}:{method}"] = _certify_and_evaluate(
                        dataset, planning, certification, iid_deployment,
                        official_test, score, mapping, starts,
                    )
                random_results = []
                for random_index in range(RANDOM_GROUPINGS):
                    random_order = np.random.default_rng(_stable_seed(
                        architecture, dataset_name, model_seed, resplit_seed,
                        score_name, units, random_index,
                    )).permutation(group_count)
                    mapping = _balanced_support_mapping(random_order, support, units)
                    starts = _best_starts(
                        dataset, planning, score, mapping, len(certification)
                    )
                    random_results.append(_certify_and_evaluate(
                        dataset, planning, certification, iid_deployment,
                        official_test, score, mapping, starts,
                    ))
                methods[f"{score_name}:{units}:random_grouping"] = _average_random(
                    random_results
                )
                if semantic is not None and units >= len(set(semantic)):
                    constrained = _plugin_plan(
                        dataset, planning, score, len(certification), units, semantic
                    )
                    methods[f"{score_name}:{units}:hierarchy_constrained"] = (
                        _certify_and_evaluate(
                            dataset, planning, certification, iid_deployment,
                            official_test, score, np.asarray(constrained.mapping),
                            constrained.starts,
                        )
                    )
        rows.append({
            "resplit_seed": resplit_seed,
            "role_counts": {
                "planning": len(planning), "certification": len(certification),
                "iid_deployment": len(iid_deployment), "official_test": len(official_test),
            },
            "role_sha256": {
                "planning": _role_hash(dataset, planning),
                "certification": _role_hash(dataset, certification),
                "iid_deployment": _role_hash(dataset, iid_deployment),
                "official_test": _role_hash(dataset, official_test),
            },
            "methods": methods,
        })
    return {
        "experiment": "iclr2027_power_aware_real_frontier",
        "architecture": architecture,
        "dataset": dataset_name,
        "model_seed": model_seed,
        "independent_unit": "trained_model_seed",
        "nested_measure": "role_resplit_within_model_seed",
        "source_trace": str(trace_path.relative_to(PROJECT_ROOT)),
        "source_trace_sha256": dataset.source_sha256,
        "class_names": class_names,
        "semantic_hierarchy": "hwu_scenario" if semantic is not None else None,
        "semantic_labels": semantic,
        "resplits": rows,
    }


def _task(arguments):
    architecture, dataset_name, model_seed, trace_path, output = arguments
    payload = run_model(architecture, dataset_name, model_seed, trace_path)
    _write(output, payload)
    return output.name, _sha256(output)


def run(output_root=DEFAULT_OUTPUT_ROOT, workers=1):
    output_root = Path(output_root).resolve()
    if output_root != DEFAULT_OUTPUT_ROOT.resolve():
        raise ValueError(f"output root must be {DEFAULT_OUTPUT_ROOT.resolve()}")
    tasks = []
    for architecture, trace_root in ARCHITECTURES.items():
        for dataset_name in DATASETS:
            for model_seed in MODEL_SEEDS:
                trace = trace_root / f"{architecture}-{dataset_name}.model-seed-{model_seed}.jsonl"
                output = output_root / f"{architecture}-{dataset_name}.model-seed-{model_seed}.json.gz"
                if not trace.is_file():
                    raise FileNotFoundError(trace)
                if output.exists():
                    raise FileExistsError(f"refusing to overwrite {output}")
                tasks.append((architecture, dataset_name, model_seed, trace, output))
    if workers == 1:
        results = [_task(task) for task in tasks]
    else:
        with get_context("spawn").Pool(workers) as pool:
            results = list(pool.imap_unordered(_task, tasks))
    status = subprocess.run(
        ["git", "status", "--short"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.splitlines()
    manifest = {
        "experiment": "iclr2027_power_aware_real_frontier_manifest",
        "preregistration": "docs/experiment-logs/2026-08-27-power-aware-frontier-preregistration.md",
        "architectures": list(ARCHITECTURES),
        "datasets": DATASETS,
        "model_seeds": MODEL_SEEDS,
        "resplit_seeds": RESPLIT_SEEDS,
        "iid_roles": {"planning": 0.20, "certification": 0.60, "deployment": 0.20},
        "source_sha256": {
            "runner": _sha256(Path(__file__)),
            "frontier": _sha256(paths.PACKAGE / "core/availability.py"),
            "certifiers": _sha256(paths.PACKAGE / "core/certifiers.py"),
            "uv_lock": _sha256(PROJECT_ROOT / "uv.lock"),
        },
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "git": {
            "commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False,
                capture_output=True, text=True,
            ).stdout.strip(),
            "dirty": bool(status), "status": status,
        },
        "artifacts": dict(sorted(results)),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"models": len(tasks), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    run(arguments.output_root, arguments.workers)
