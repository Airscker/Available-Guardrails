"""Held-out candidate selection for the mixture-matched real frontier."""

from __future__ import annotations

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

from bandit_tool.intent import power_frontier as base
from bandit_tool.core import availability as frontier
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
OUTPUT_ROOT = paths.RESULTS / "cross_validated_power_real"
TRACE_ROOTS = {
    "deberta": paths.MODELS / "deberta" / "traces",
    "distilroberta": paths.MODELS / "distilroberta" / "traces",
}
TIE_TOLERANCE = 1e-12


def _write(path, payload):
    encoded = (json.dumps(base._jsonable(payload), sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _split_planning(planning, *seed_parts):
    shuffled = np.random.default_rng(base._stable_seed(*seed_parts)).permutation(
        np.asarray(planning, dtype=int)
    )
    split = len(shuffled) // 2
    return shuffled[:split], shuffled[split:]


def _score_frozen_plan(
    dataset, selection, score, mapping, starts, certification_size
):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    units = int(np.max(mapping)) + 1
    level = base.DELTA / units
    value = 0.0
    for unit in range(units):
        group_mask = np.isin(predictions[selection], np.flatnonzero(mapping == unit))
        selected = group_mask & (score[selection] >= starts[unit])
        count = int(selected.sum())
        errors = int((selected & ~correct[selection]).sum())
        q = count / len(selection)
        projected_n = int(np.floor(certification_size * q))
        r = (errors + 0.5) / (count + 1.0)
        value += q * frontier.exact_availability(
            projected_n, r, base.TAU, level
        )
    return float(value)


def _heldout_plan(
    dataset,
    construction,
    selection,
    construction_score,
    final_score,
    full_planning,
    certification_size,
    units,
    seed_parts,
):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    groups = np.arange(int(predictions.max()) + 1)
    order = frontier.reliability_order(
        predictions, correct, construction_score, construction, groups
    )
    support = np.asarray([
        np.sum(predictions[construction] == group) for group in groups
    ])
    support_mapping = base._balanced_support_mapping(order, support, units)
    equal_mapping = base._equal_count_mapping(order, units)
    plugin = base._plugin_plan(
        dataset, construction, construction_score, certification_size, units
    )
    candidates = [
        (
            "support_balanced",
            support_mapping,
            base._best_starts(
                dataset, construction, construction_score, support_mapping,
                certification_size,
            ),
        ),
        (
            "equal_count",
            equal_mapping,
            base._best_starts(
                dataset, construction, construction_score, equal_mapping,
                certification_size,
            ),
        ),
        ("power_plugin", np.asarray(plugin.mapping), plugin.starts),
    ]
    for random_index in range(base.RANDOM_GROUPINGS):
        random_order = np.random.default_rng(base._stable_seed(
            *seed_parts, "candidate", random_index
        )).permutation(len(groups))
        mapping = base._balanced_support_mapping(random_order, support, units)
        candidates.append((
            f"random_grouping_{random_index}",
            mapping,
            base._best_starts(
                dataset, construction, construction_score, mapping,
                certification_size,
            ),
        ))
    scored = [
        (
            name,
            mapping,
            _score_frozen_plan(
                dataset, selection, construction_score, mapping, starts,
                certification_size,
            ),
        )
        for name, mapping, starts in candidates
    ]
    selected = scored[0]
    for candidate in scored[1:]:
        if candidate[2] > selected[2] + TIE_TOLERANCE:
            selected = candidate
    name, mapping, objective = selected
    starts = base._best_starts(
        dataset, full_planning, final_score, mapping, certification_size
    )
    return np.asarray(mapping), starts, name, objective, {
        candidate_name: value for candidate_name, _, value in scored
    }


def run_model(architecture, dataset_name, model_seed, trace_path):
    dataset = load_trace_dataset(
        trace_path, name=f"{architecture}-{dataset_name}-model-seed-{model_seed}"
    )
    class_names = base._trace_class_names(trace_path)
    group_count = len(class_names)
    evaluation = np.flatnonzero(dataset.split == "eval")
    official_test = np.flatnonzero(dataset.split == "test")
    rows = []
    for resplit_seed in base.RESPLIT_SEEDS:
        shuffled = np.random.default_rng(resplit_seed).permutation(evaluation)
        plan_end = int(0.20 * len(shuffled))
        cert_end = int(0.80 * len(shuffled))
        planning = shuffled[:plan_end]
        certification = shuffled[plan_end:cert_end]
        iid_deployment = shuffled[cert_end:]
        construction, selection = _split_planning(
            planning, architecture, dataset_name, model_seed, resplit_seed,
            "construction-selection",
        )
        methods = {}
        selections = {}
        correct = dataset.labels == dataset.predictions
        groups = np.arange(group_count)
        for score_name in base.SCORES:
            construction_score = base.allocation._fit_score(
                dataset, construction, score_name
            )
            final_score = base.allocation._fit_score(dataset, planning, score_name)
            final_order = frontier.reliability_order(
                dataset.predictions, correct, final_score, planning, groups
            )
            final_support = np.asarray([
                np.sum(dataset.predictions[planning] == group) for group in groups
            ])
            for units in base.requested_unit_grid(group_count):
                mapping, starts, family, objective, candidate_objectives = (
                    _heldout_plan(
                        dataset, construction, selection, construction_score,
                        final_score, planning, len(certification), units,
                        (
                            architecture, dataset_name, model_seed, resplit_seed,
                            score_name, units, "real-heldout",
                        ),
                    )
                )
                methods[f"{score_name}:{units}:power_cross_validated"] = (
                    base._certify_and_evaluate(
                        dataset, planning, certification, iid_deployment,
                        official_test, final_score, mapping, starts,
                    )
                )
                selections[f"{score_name}:{units}"] = {
                    "selected_candidate_family": family,
                    "selection_objective": objective,
                    "candidate_objectives": candidate_objectives,
                }

                plugin = base._plugin_plan(
                    dataset, planning, final_score, len(certification), units
                )
                support_mapping = base._balanced_support_mapping(
                    final_order, final_support, units
                )
                equal_mapping = base._equal_count_mapping(final_order, units)
                baseline_plans = {
                    "power_plugin": (np.asarray(plugin.mapping), plugin.starts),
                    "support_balanced": (
                        support_mapping,
                        base._best_starts(
                            dataset, planning, final_score, support_mapping,
                            len(certification),
                        ),
                    ),
                    "equal_count": (
                        equal_mapping,
                        base._best_starts(
                            dataset, planning, final_score, equal_mapping,
                            len(certification),
                        ),
                    ),
                }
                for method, (baseline_mapping, baseline_starts) in baseline_plans.items():
                    methods[f"{score_name}:{units}:{method}"] = (
                        base._certify_and_evaluate(
                            dataset, planning, certification, iid_deployment,
                            official_test, final_score, baseline_mapping,
                            baseline_starts,
                        )
                    )
                random_results = []
                for random_index in range(base.RANDOM_GROUPINGS):
                    random_order = np.random.default_rng(base._stable_seed(
                        architecture, dataset_name, model_seed, resplit_seed,
                        score_name, units, "evaluation-random", random_index,
                    )).permutation(group_count)
                    random_mapping = base._balanced_support_mapping(
                        random_order, final_support, units
                    )
                    random_starts = base._best_starts(
                        dataset, planning, final_score, random_mapping,
                        len(certification),
                    )
                    random_results.append(base._certify_and_evaluate(
                        dataset, planning, certification, iid_deployment,
                        official_test, final_score, random_mapping, random_starts,
                    ))
                methods[f"{score_name}:{units}:random_grouping"] = (
                    base._average_random(random_results)
                )
        rows.append({
            "resplit_seed": resplit_seed,
            "role_counts": {
                "construction": len(construction), "selection": len(selection),
                "certification": len(certification),
                "iid_deployment": len(iid_deployment),
                "official_test": len(official_test),
            },
            "role_sha256": {
                "construction": base._role_hash(dataset, construction),
                "selection": base._role_hash(dataset, selection),
                "certification": base._role_hash(dataset, certification),
                "iid_deployment": base._role_hash(dataset, iid_deployment),
                "official_test": base._role_hash(dataset, official_test),
            },
            "selections": selections,
            "methods": methods,
        })
    return {
        "experiment": "iclr2027_cross_validated_power_real",
        "architecture": architecture,
        "dataset": dataset_name,
        "model_seed": model_seed,
        "independent_unit": "trained_model_seed",
        "nested_measure": "role_resplit_within_model_seed",
        "source_trace": str(trace_path.relative_to(PROJECT_ROOT)),
        "source_trace_sha256": dataset.source_sha256,
        "class_names": class_names,
        "resplits": rows,
    }


def _task(arguments):
    architecture, dataset_name, model_seed, trace_path, output = arguments
    payload = run_model(architecture, dataset_name, model_seed, trace_path)
    _write(output, payload)
    return output.name, base._sha256(output)


def run(workers=30):
    tasks = []
    for architecture, trace_root in TRACE_ROOTS.items():
        for dataset_name in base.DATASETS:
            for model_seed in base.MODEL_SEEDS:
                trace = trace_root / (
                    f"{architecture}-{dataset_name}.model-seed-{model_seed}.jsonl"
                )
                output = OUTPUT_ROOT / (
                    f"{architecture}-{dataset_name}.model-seed-{model_seed}.json.gz"
                )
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
        "experiment": "iclr2027_cross_validated_power_real_manifest",
        "preregistration": "docs/experiment-logs/2026-08-27-heldout-real-planner-preregistration.md",
        "architectures": list(TRACE_ROOTS), "datasets": base.DATASETS,
        "model_seeds": base.MODEL_SEEDS, "resplit_seeds": base.RESPLIT_SEEDS,
        "roles": {
            "construction": 0.10, "selection": 0.10,
            "certification": 0.60, "iid_deployment": 0.20,
        },
        "source_sha256": {
            "runner": base._sha256(Path(__file__)),
            "base_real_runner": base._sha256(paths.PACKAGE / "intent/power_frontier.py"),
            "frontier": base._sha256(paths.PACKAGE / "core/availability.py"),
            "certifiers": base._sha256(paths.PACKAGE / "core/certifiers.py"),
            "uv_lock": base._sha256(PROJECT_ROOT / "uv.lock"),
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
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"models": len(tasks), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    run()
