"""Nested model-seed replication for the certification claims."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import sklearn

from bandit_tool.core import label_allocation as allocation
from bandit_tool.core import matched_certification as global_lane
from bandit_tool.core.traces import load_trace_dataset, split_eval_roles
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
TRACE_ROOT = paths.MODELS / "deberta" / "traces"
DEFAULT_ROOT = paths.RESULTS / "outer_replication"
DATASETS = ("clinc", "banking", "hwu")
MODEL_SEEDS = tuple(range(5))
RESPLIT_SEEDS = tuple(range(30))
TAU = 0.9
DELTA = 0.1
BOOTSTRAP_REPLICATES = 20_000
GLOBAL_SCORES = ("raw_confidence", "qhat")
GLOBAL_CERTIFIERS = (
    "ours_planned_fs",
    "ltt_bonferroni",
    "ltt_holm",
    "coin_cp",
    "coin_hoeffding",
)
ALLOCATION_POPULATIONS = ("per_class_marginal", "per_class_simultaneous")
PRIMARY_METRICS = (
    "coverage",
    "certified",
    "served_count",
    "global_precision",
)
ALLOCATION_EXTRA_METRICS = (
    "certified_units",
    "total_units",
    "certified_traffic_share",
    "worst_available_unit_precision",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_gzip(path: Path, payload) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0
        ) as compressed:
            compressed.write(encoded)


def read_json_gzip(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def validate_root(root: Path) -> Path:
    root = Path(root).resolve()
    expected = DEFAULT_ROOT.resolve()
    if root != expected and expected not in root.parents:
        raise ValueError(f"root must be within {expected}")
    return root


def trace_path(dataset: str, model_seed: int) -> Path:
    return TRACE_ROOT / f"deberta-{dataset}.model-seed-{model_seed}.jsonl"


def raw_path(root: Path, dataset: str, model_seed: int) -> Path:
    return root / "raw" / f"{dataset}.model-seed-{model_seed}.json.gz"


def git_state():
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "score_select": __import__("SCoRE").__version__,
    }


def slim_global(result):
    certification = result["certification"]
    return {key: result[key] for key in PRIMARY_METRICS} | {
        "no_certificate": result["no_certificate"],
        "threshold": certification.get("threshold"),
        "calibration_selected_count": certification.get("selected_count"),
        "calibration_error_count": certification.get("error_count"),
        "calibration_upper_bound": certification.get("upper_bound"),
    }


def slim_allocation(result):
    return {
        key: result[key] for key in PRIMARY_METRICS + ALLOCATION_EXTRA_METRICS
    }


def run_resplit(dataset, resplit_seed: int):
    roles = split_eval_roles(dataset, resplit_seed)
    global_result = global_lane.run_seed(
        dataset, roles, resplit_seed, TAU, DELTA
    )
    selected_global = {
        f"{score}:{certifier}": slim_global(
            global_result["methods"][f"{score}:{certifier}"]
        )
        for score in GLOBAL_SCORES
        for certifier in GLOBAL_CERTIFIERS
    }

    eval_indices = np.flatnonzero(dataset.split == "eval")
    test_indices = np.flatnonzero(dataset.split == "test")
    shuffled = np.random.default_rng(resplit_seed).permutation(eval_indices)
    development_count = int(0.20 * len(shuffled))
    development = shuffled[:development_count]
    certification = shuffled[development_count:]
    selected_allocation = {}
    for score in GLOBAL_SCORES:
        for population in ALLOCATION_POPULATIONS:
            historical = allocation._run_split_policy(
                dataset, roles["planning_A"], roles["score_fit_B1"],
                roles["certification_B2"], test_indices, score, population,
                TAU, DELTA, "historical_40_36_24",
            )
            efficient = allocation._run_split_policy(
                dataset, development, development, certification, test_indices,
                score, population, TAU, DELTA, "two_way_dev_20",
            )
            selected_allocation[
                f"{score}:historical_40_36_24:{population}"
            ] = slim_allocation(historical)
            selected_allocation[
                f"{score}:two_way_dev_20:{population}"
            ] = slim_allocation(efficient)
    return {
        "resplit_seed": resplit_seed,
        "role_sha256": global_result["role_sha256"],
        "role_budget": global_result["role_budget"],
        "global": selected_global,
        "allocation": selected_allocation,
    }


def run_model(root: Path, dataset_name: str, model_seed: int, force=False):
    root = validate_root(root)
    if dataset_name not in DATASETS or model_seed not in MODEL_SEEDS:
        raise ValueError("dataset/model seed is outside the frozen design")
    source = trace_path(dataset_name, model_seed)
    output = raw_path(root, dataset_name, model_seed)
    if output.exists() and not force:
        raise FileExistsError(f"output exists; use --force: {output}")
    dataset = load_trace_dataset(
        source, name=f"deberta-{dataset_name}-model-seed-{model_seed}"
    )
    test = np.flatnonzero(dataset.split == "test")
    correct = dataset.labels == dataset.predictions
    payload = {
        "schema_version": 1,
        "experiment": "iclr2027_independent_deberta_outer_replication_analysis",
        "dataset": dataset_name,
        "model_seed": model_seed,
        "independent_unit": "fine_tuned_model_seed",
        "repeated_measure": "calibration_role_resplit_nested_within_model_seed",
        "tau": TAU,
        "delta": DELTA,
        "source_trace": {
            "path": str(source.relative_to(PROJECT_ROOT)),
            "sha256": dataset.source_sha256,
        },
        "base_test_accuracy_including_oos": float(correct[test].mean()),
        "eval_count": int((dataset.split == "eval").sum()),
        "test_count": len(test),
        "environment": environment(),
        "git": git_state(),
        "uv_lock_sha256": sha256_file(PROJECT_ROOT / "uv.lock"),
        "runner_sha256": sha256_file(Path(__file__)),
        "dependencies_sha256": {
            name: sha256_file(paths.PACKAGE / name)
            for name in (
                "core/certifiers.py", "core/label_allocation.py",
                "core/matched_certification.py", "core/traces.py",
            )
        },
        "score_native_methods": allocation._score_native(dataset, TAU),
        "resplits": [run_resplit(dataset, seed) for seed in RESPLIT_SEEDS],
    }
    write_json_gzip(output, payload)
    print(f"wrote {output}")
    return output


def hierarchical_summary(arrays, *, seed: int, replicates=BOOTSTRAP_REPLICATES):
    usable = [np.asarray(values, dtype=float) for values in arrays if len(values)]
    if not usable:
        return None
    model_means = np.asarray([values.mean() for values in usable])
    rng = np.random.default_rng(seed)
    model_count = len(usable)
    sampled_models = rng.integers(
        0, model_count, size=(replicates, model_count)
    )
    within_means = np.empty((replicates, model_count), dtype=float)
    for slot in range(model_count):
        for source_model, values in enumerate(usable):
            mask = sampled_models[:, slot] == source_model
            selected_count = int(mask.sum())
            if not selected_count:
                continue
            draws = rng.integers(
                0, len(values), size=(selected_count, len(values))
            )
            within_means[mask, slot] = values[draws].mean(axis=1)
    bootstraps = within_means.mean(axis=1)
    return {
        "mean_of_model_means": float(model_means.mean()),
        "between_model_sd": (
            float(model_means.std(ddof=1)) if model_count > 1 else None
        ),
        "hierarchical_bootstrap_95_interval": [
            float(np.quantile(bootstraps, 0.025)),
            float(np.quantile(bootstraps, 0.975)),
        ],
        "independent_model_count": model_count,
        "resplit_counts_by_model": [len(values) for values in usable],
        "bootstrap_replicates": replicates,
    }


def metric_arrays(rows, section: str, method: str, metric: str):
    arrays = []
    for row in rows:
        values = [
            resplit[section][method][metric]
            for resplit in row["resplits"]
            if resplit[section][method][metric] is not None
        ]
        arrays.append(values)
    return arrays


def paired_arrays(rows, section: str, challenger: str, baseline: str, metric: str):
    arrays = []
    for row in rows:
        values = []
        for resplit in row["resplits"]:
            left = resplit[section][challenger][metric]
            right = resplit[section][baseline][metric]
            if left is not None and right is not None:
                values.append(float(left) - float(right))
        arrays.append(values)
    return arrays


def summarize_section(rows, section: str, methods, metrics, seed_offset: int):
    summaries = {}
    counter = 0
    for method in methods:
        summaries[method] = {}
        for metric in metrics:
            summaries[method][metric] = hierarchical_summary(
                metric_arrays(rows, section, method, metric),
                seed=seed_offset + counter,
            )
            counter += 1
    return summaries


def summarize_native(rows, seed_offset: int):
    methods = sorted(rows[0]["score_native_methods"])
    result = {}
    for offset, method in enumerate(methods):
        values = [row["score_native_methods"][method]["coverage"] for row in rows]
        result[method] = hierarchical_summary(
            [[value] for value in values], seed=seed_offset + offset
        )
    return result


def paired_summaries(rows, seed_offset: int):
    comparisons = {}
    counter = 0
    for score in GLOBAL_SCORES:
        challenger = f"{score}:ours_planned_fs"
        for baseline in GLOBAL_CERTIFIERS[1:]:
            reference = f"{score}:{baseline}"
            key = f"{challenger}-minus-{reference}"
            comparisons[key] = {}
            for metric in ("coverage", "certified"):
                comparisons[key][metric] = hierarchical_summary(
                    paired_arrays(rows, "global", challenger, reference, metric),
                    seed=seed_offset + counter,
                )
                counter += 1
    for score in GLOBAL_SCORES:
        for population in ALLOCATION_POPULATIONS:
            challenger = f"{score}:two_way_dev_20:{population}"
            reference = f"{score}:historical_40_36_24:{population}"
            key = f"{challenger}-minus-{reference}"
            comparisons[key] = {}
            for metric in ("coverage", "certified", "certified_units"):
                comparisons[key][metric] = hierarchical_summary(
                    paired_arrays(rows, "allocation", challenger, reference, metric),
                    seed=seed_offset + counter,
                )
                counter += 1
    return comparisons


def aggregate(root: Path, force=False):
    root = validate_root(root)
    output = root / "aggregate_outer_replication.json"
    csv_output = root / "outer_replication_summary.csv"
    existing = [path for path in (output, csv_output) if path.exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist; use --force: {existing[0]}")
    dataset_results = {}
    csv_rows = []
    for dataset_index, dataset_name in enumerate(DATASETS):
        paths = [raw_path(root, dataset_name, seed) for seed in MODEL_SEEDS]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing raw artifact: {missing[0]}")
        rows = [read_json_gzip(path) for path in paths]
        if [row["model_seed"] for row in rows] != list(MODEL_SEEDS):
            raise ValueError(f"{dataset_name}: incomplete model seeds")
        if any(len(row["resplits"]) != len(RESPLIT_SEEDS) for row in rows):
            raise ValueError(f"{dataset_name}: incomplete nested resplits")
        global_methods = sorted(rows[0]["resplits"][0]["global"])
        allocation_methods = sorted(rows[0]["resplits"][0]["allocation"])
        seed_base = 100_000 * (dataset_index + 1)
        global_summary = summarize_section(
            rows, "global", global_methods, PRIMARY_METRICS, seed_base
        )
        allocation_summary = summarize_section(
            rows, "allocation", allocation_methods,
            PRIMARY_METRICS + ALLOCATION_EXTRA_METRICS, seed_base + 10_000,
        )
        dataset_results[dataset_name] = {
            "independent_model_count": len(MODEL_SEEDS),
            "nested_resplits_per_model": len(RESPLIT_SEEDS),
            "raw_artifact_sha256": {path.name: sha256_file(path) for path in paths},
            "base_test_accuracy_including_oos": hierarchical_summary(
                [[row["base_test_accuracy_including_oos"]] for row in rows],
                seed=seed_base + 20_000,
            ),
            "global": global_summary,
            "allocation": allocation_summary,
            "score_native": summarize_native(rows, seed_base + 30_000),
            "paired_differences": paired_summaries(rows, seed_base + 40_000),
        }
        for section, summaries in (
            ("global", global_summary), ("allocation", allocation_summary)
        ):
            for method, metrics in summaries.items():
                for metric, summary in metrics.items():
                    if summary is None:
                        continue
                    csv_rows.append({
                        "dataset": dataset_name, "section": section,
                        "method": method, "metric": metric,
                        "mean": summary["mean_of_model_means"],
                        "ci_low": summary["hierarchical_bootstrap_95_interval"][0],
                        "ci_high": summary["hierarchical_bootstrap_95_interval"][1],
                        "between_model_sd": summary["between_model_sd"],
                        "independent_models": summary["independent_model_count"],
                    })
    payload = {
        "schema_version": 1,
        "experiment": "iclr2027_independent_deberta_outer_replication_aggregate",
        "independent_unit": "fine_tuned_model_seed",
        "repeated_measure": "30_calibration_resplits_nested_within_model_seed",
        "uncertainty": (
            "percentile hierarchical bootstrap; resample model seeds first and "
            "resplits within sampled model seed; equal model-seed weighting"
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "tau": TAU,
        "delta": DELTA,
        "environment": environment(),
        "git": git_state(),
        "uv_lock_sha256": sha256_file(PROJECT_ROOT / "uv.lock"),
        "runner_sha256": sha256_file(Path(__file__)),
        "datasets": dataset_results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with csv_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"wrote {output}")
    print(f"wrote {csv_output}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.aggregate:
        if arguments.dataset is not None or arguments.model_seed is not None:
            raise ValueError("--aggregate cannot be combined with model arguments")
        aggregate(arguments.root, arguments.force)
    else:
        if arguments.dataset is None or arguments.model_seed is None:
            raise ValueError("--dataset and --model-seed are required")
        run_model(arguments.root, arguments.dataset, arguments.model_seed, arguments.force)


if __name__ == "__main__":
    main()
