"""Model-level aggregation for held-out real-trace planner selection."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bandit_tool.intent import aggregate_power_frontier as common
from bandit_tool.intent import cross_validated_power as experiment
from bandit_tool.intent import power_frontier as base


ROOT = experiment.OUTPUT_ROOT
OUTPUT = ROOT / "aggregate_cross_validated_power_real.json.gz"
SEED_CSV = ROOT / "seed_level_effects.csv"
METHODS = (
    "power_cross_validated", "support_balanced", "equal_count",
    "power_plugin", "random_grouping",
)


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _write(path, payload):
    encoded = (json.dumps(payload, sort_keys=True) + "\n").encode()
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _method_mean(model, key, distribution, metric):
    values = []
    for resplit in model["resplits"]:
        row = resplit["methods"][key]
        value = row[metric] if distribution is None else row[distribution][metric]
        if value is not None:
            values.append(float(value))
    return float(np.mean(values)) if values else None


def _summary_optional(values):
    usable = [float(value) for value in values if value is not None]
    return common._summary(usable) if usable else None


def run():
    if OUTPUT.exists() or SEED_CSV.exists():
        raise FileExistsError("refusing to overwrite held-out real aggregates")
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = sorted(ROOT.glob("*.model-seed-*.json.gz"))
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if hashes != manifest["artifacts"]:
        raise ValueError("held-out real artifact hash mismatch")
    models = [_read(path) for path in paths]
    datasets = {}
    seed_rows = []
    selection_counts = Counter()
    for architecture in manifest["architectures"]:
        datasets[architecture] = {}
        for dataset in manifest["datasets"]:
            selected = sorted(
                [m for m in models if m["architecture"] == architecture and m["dataset"] == dataset],
                key=lambda row: row["model_seed"],
            )
            if len(selected) != 5:
                raise ValueError(f"missing models for {architecture}/{dataset}")
            group_count = len(selected[0]["class_names"])
            analyses = {}
            for score in base.SCORES:
                for units in base.requested_unit_grid(group_count):
                    for model in selected:
                        for resplit in model["resplits"]:
                            family = resplit["selections"][f"{score}:{units}"][
                                "selected_candidate_family"
                            ]
                            selection_counts[f"{architecture}:{dataset}:{score}:{units}:{family}"] += 1
                    for distribution in (
                        "iid_eval_mixture", "official_test_shifted_mixture"
                    ):
                        for metric in (
                            "coverage", "certified_traffic_share", "global_precision",
                            "worst_available_unit_precision",
                        ):
                            method_values = {}
                            for method in METHODS:
                                key = f"{score}:{units}:{method}"
                                method_values[method] = [
                                    _method_mean(model, key, distribution, metric)
                                    for model in selected
                                ]
                            entry = {
                                "methods": {
                                    method: _summary_optional(values)
                                    for method, values in method_values.items()
                                },
                                "paired": {},
                            }
                            for baseline in METHODS[1:]:
                                differences = [
                                    float(left) - float(right)
                                    for left, right in zip(
                                        method_values["power_cross_validated"],
                                        method_values[baseline],
                                    )
                                    if left is not None and right is not None
                                ]
                                entry["paired"][
                                    f"power_cross_validated-minus-{baseline}"
                                ] = _summary_optional(differences)
                                for model, left, right in zip(
                                    selected,
                                    method_values["power_cross_validated"],
                                    method_values[baseline],
                                ):
                                    if left is None or right is None:
                                        continue
                                    seed_rows.append({
                                        "architecture": architecture, "dataset": dataset,
                                        "model_seed": model["model_seed"], "score": score,
                                        "requested_units": units, "distribution": distribution,
                                        "metric": metric, "baseline": baseline,
                                        "paired_effect": float(left) - float(right),
                                    })
                            analyses[f"{score}:{units}:{distribution}:{metric}"] = entry
            datasets[architecture][dataset] = {
                "independent_model_count": 5,
                "nested_resplits_per_model": 30,
                "analyses": analyses,
            }
    payload = {
        "experiment": "iclr2027_cross_validated_power_real_aggregate",
        "independent_unit": "trained_model_seed",
        "nested_measure": "role_resplit_within_model_seed",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "datasets": datasets,
        "selection_counts": dict(selection_counts),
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
        "seed_csv": str(SEED_CSV),
        "seed_csv_sha256": hashlib.sha256(SEED_CSV.read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    run()
