"""Seed-level aggregation for the mixture-matched real frontier study."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from bandit_tool.intent import power_frontier as experiment


ROOT = experiment.DEFAULT_OUTPUT_ROOT
OUTPUT = ROOT / "aggregate_power_frontier_real.json.gz"
SEED_CSV = ROOT / "seed_level_effects.csv"


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _write(path, payload):
    encoded = (json.dumps(payload, sort_keys=True) + "\n").encode()
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    loo = [float(np.delete(values, index).mean()) for index in range(len(values))]
    positive = int(np.sum(values > 0))
    negative = int(np.sum(values < 0))
    nonzero = positive + negative
    two_sided_sign = None
    if nonzero:
        tail = min(positive, negative)
        probability = sum(
            math.comb(nonzero, count) for count in range(tail + 1)
        ) / (2**nonzero)
        two_sided_sign = min(1.0, 2.0 * probability)
    return {
        "n_independent_models": int(len(values)),
        "values": values.tolist(),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "positive_models": positive,
        "zero_models": int(np.sum(values == 0)),
        "negative_models": negative,
        "exact_two_sided_sign_p": two_sided_sign,
        "leave_one_model_out_mean_range": [min(loo), max(loo)] if loo else None,
    }


def _method_mean(model, key, distribution, metric):
    values = []
    for resplit in model["resplits"]:
        method = resplit["methods"].get(key)
        if method is None:
            continue
        if distribution is None:
            value = method[metric]
        else:
            value = method[distribution][metric]
        if value is not None:
            values.append(float(value))
    return float(np.mean(values)) if values else None


def run(root=ROOT):
    root = Path(root).resolve()
    if root != ROOT.resolve():
        raise ValueError(f"root must be {ROOT.resolve()}")
    if OUTPUT.exists() or SEED_CSV.exists():
        raise FileExistsError("refusing to overwrite aggregate outputs")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = sorted(root.glob("*.model-seed-*.json.gz"))
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if hashes != manifest["artifacts"]:
        raise ValueError("real frontier artifact hash mismatch")
    models = [_read(path) for path in paths]
    grouped = {}
    seed_rows = []
    for architecture in manifest["architectures"]:
        grouped[architecture] = {}
        for dataset in manifest["datasets"]:
            selected = sorted(
                [row for row in models if row["architecture"] == architecture and row["dataset"] == dataset],
                key=lambda row: row["model_seed"],
            )
            if len(selected) != len(manifest["model_seeds"]):
                raise ValueError(f"missing independent models for {architecture}/{dataset}")
            group_count = len(selected[0]["class_names"])
            analyses = {}
            for score in experiment.SCORES:
                for units in experiment.requested_unit_grid(group_count):
                    for distribution in (
                        "iid_eval_mixture", "official_test_shifted_mixture"
                    ):
                        for metric in (
                            "coverage", "global_precision",
                            "worst_available_unit_precision",
                            "certified_traffic_share",
                        ):
                            method_values = {}
                            for method in (
                                "power_plugin", "support_balanced", "equal_count",
                                "random_grouping",
                            ):
                                key = f"{score}:{units}:{method}"
                                method_values[method] = [
                                    _method_mean(model, key, distribution, metric)
                                    for model in selected
                                ]
                            analysis_key = f"{score}:{units}:{distribution}:{metric}"
                            analyses[analysis_key] = {
                                "methods": {
                                    method: _summary([value for value in values if value is not None])
                                    for method, values in method_values.items()
                                },
                                "paired": {},
                            }
                            plugin = method_values["power_plugin"]
                            for baseline in (
                                "support_balanced", "equal_count", "random_grouping"
                            ):
                                differences = [
                                    left - right for left, right in zip(
                                        plugin, method_values[baseline]
                                    ) if left is not None and right is not None
                                ]
                                summary = _summary(differences)
                                analyses[analysis_key]["paired"][
                                    f"power_plugin-minus-{baseline}"
                                ] = summary
                                if metric == "coverage":
                                    for model, difference in zip(selected, differences):
                                        seed_rows.append({
                                            "architecture": architecture,
                                            "dataset": dataset,
                                            "model_seed": model["model_seed"],
                                            "score": score,
                                            "requested_units": units,
                                            "distribution": distribution,
                                            "baseline": baseline,
                                            "paired_coverage": difference,
                                        })
            # Certified unit counts do not belong to a deployment distribution.
            for score in experiment.SCORES:
                for units in experiment.requested_unit_grid(group_count):
                    key = f"{score}:{units}:power_plugin"
                    values = [
                        _method_mean(model, key, None, "certified_units")
                        for model in selected
                    ]
                    analyses[f"{score}:{units}:certified_units"] = _summary(values)
            if dataset == "hwu":
                semantic = {}
                domain_count = len(set(selected[0]["semantic_labels"]))
                for score in experiment.SCORES:
                    for units in experiment.requested_unit_grid(group_count):
                        if units < domain_count:
                            continue
                        for distribution in (
                            "iid_eval_mixture", "official_test_shifted_mixture"
                        ):
                            constrained_key = f"{score}:{units}:hierarchy_constrained"
                            plugin_key = f"{score}:{units}:power_plugin"
                            differences = []
                            for model in selected:
                                constrained = _method_mean(
                                    model, constrained_key, distribution, "coverage"
                                )
                                unconstrained = _method_mean(
                                    model, plugin_key, distribution, "coverage"
                                )
                                differences.append(constrained - unconstrained)
                            semantic[f"{score}:{units}:{distribution}"] = _summary(differences)
                analyses["hierarchy_constrained_minus_unconstrained_coverage"] = semantic
            grouped[architecture][dataset] = {
                "independent_model_count": len(selected),
                "nested_resplits_per_model": len(selected[0]["resplits"]),
                "analyses": analyses,
            }
    payload = {
        "experiment": "iclr2027_power_aware_real_frontier_aggregate",
        "independent_unit": "trained_model_seed",
        "nested_measure": "role_resplit_within_model_seed",
        "inference_note": (
            "All values are model-level means. Exact sign summaries use at most "
            "five independent models; resplits do not increase outer n."
        ),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "datasets": grouped,
        "seed_rows": seed_rows,
    }
    _write(OUTPUT, payload)
    with SEED_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(seed_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(seed_rows)
    print(json.dumps({
        "output": str(OUTPUT), "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "seed_csv": str(SEED_CSV), "seed_csv_sha256": hashlib.sha256(SEED_CSV.read_bytes()).hexdigest(),
    }, indent=2))
    return payload


if __name__ == "__main__":
    run()
