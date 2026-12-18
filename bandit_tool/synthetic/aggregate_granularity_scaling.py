"""Aggregate independent granularity-scaling cells and support-law validation."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.synthetic import granularity_scaling as experiment


DEFAULT_ROOT = experiment.DEFAULT_OUTPUT_ROOT
METRICS = (
    "coverage", "certified", "certified_units", "total_units",
    "granularity_fraction", "certified_traffic_share",
    "worst_population_precision", "false_certified_units",
)


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _summary(values):
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if not len(values):
        return None
    mean = float(values.mean())
    std = float(values.std())
    standard_error = std / np.sqrt(len(values))
    return {
        "n_independent_trials": int(len(values)),
        "mean": mean, "std": std,
        "standard_error_of_mean": float(standard_error),
        "normal_95_interval_for_design_mean": [
            mean - 1.96 * standard_error, mean + 1.96 * standard_error
        ],
        "quantiles_2_5_97_5": [
            float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))
        ],
    }


def _digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def aggregate_mode(root, mode):
    paths = sorted((Path(root) / mode).glob("cell-*.json.gz"))
    manifest_path = Path(root) / mode / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    expected = experiment.selected_cells(mode)
    if len(paths) != len(expected):
        raise ValueError(f"{mode}: expected {len(expected)} cells, found {len(paths)}")
    cells = [_read(path) for path in paths]
    if [cell["cell"] for cell in cells] != expected:
        raise ValueError(f"{mode}: cell order/configuration mismatch")
    expected_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    if manifest.get("artifacts") != expected_hashes:
        raise ValueError(f"{mode}: manifest artifact hashes do not match")
    summaries = []
    pooled = {method: {metric: [] for metric in METRICS} for method in experiment.METHODS}
    pooled_paired = {
        baseline: {
            metric: [] for metric in ("coverage", "certified_traffic_share", "certified_units")
        }
        for baseline in ("fixed_five_simultaneous", "per_class_simultaneous")
    }
    validity_tests = []
    for cell in cells:
        method_summary = {}
        for method, values in cell["methods"].items():
            method_summary[method] = {
                metric: _summary(values[metric]) for metric in METRICS
            }
            method_summary[method]["false_certification_summary"] = values.get(
                "false_certification_summary"
            )
            for metric in METRICS:
                pooled[method][metric].extend(values[metric])
            false_summary = values.get("false_certification_summary")
            if false_summary is not None:
                events = false_summary["events"]
                trials = false_summary["trials"]
                nominal = cell["cell"]["delta"]
                validity_tests.append({
                    "cell_id": cell["cell_id"], "method": method,
                    "events": events, "trials": trials, "nominal_delta": nominal,
                    "excess_p_value": (
                        float(binom.sf(events - 1, trials, nominal)) if events else 1.0
                    ),
                })
        paired = {}
        adaptive = cell["methods"]["support_adaptive_simultaneous"]
        for baseline in ("fixed_five_simultaneous", "per_class_simultaneous"):
            paired[f"adaptive-minus-{baseline}"] = {
                metric: _summary([
                    left - right for left, right in zip(
                        adaptive[metric], cell["methods"][baseline][metric]
                    ) if left is not None and right is not None
                ])
                for metric in ("coverage", "certified_traffic_share", "certified_units")
            }
            for metric in pooled_paired[baseline]:
                pooled_paired[baseline][metric].extend([
                    left - right for left, right in zip(
                        adaptive[metric], cell["methods"][baseline][metric]
                    ) if left is not None and right is not None
                ])
        summaries.append({
            "cell_id": cell["cell_id"], "cell": cell["cell"],
            "heldout_support_law_validation": cell["heldout_support_law_validation"],
            "trials": cell["trials"], "methods": method_summary,
            "paired_differences": paired,
        })
    factor_summary = {}
    for method in experiment.METHODS:
        factor_summary[method] = {}
        for factor in ("n", "K", "traffic", "heterogeneity", "tau", "delta", "score"):
            factor_summary[method][factor] = {}
            for level in sorted({str(cell["cell"][factor]) for cell in cells}):
                selected = [
                    cell for cell in cells if str(cell["cell"][factor]) == level
                ]
                factor_summary[method][factor][level] = {
                    metric: _summary([
                        value
                        for cell in selected
                        for value in cell["methods"][method][metric]
                    ])
                    for metric in ("coverage", "certified_traffic_share", "certified_units")
                }
    family_alpha = 0.05 / len(validity_tests)
    validity_tests.sort(key=lambda item: item["excess_p_value"])
    return {
        "mode": mode, "cells": len(cells),
        "trials_per_cell": cells[0]["trials"],
        "artifact_sha256": _digest(paths),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest": manifest,
        "cell_summaries": summaries,
        "factor_summary": factor_summary,
        "overall_method_summary": {
            method: {metric: _summary(values) for metric, values in metrics.items()}
            for method, metrics in pooled.items()
        },
        "overall_paired_differences": {
            f"support_adaptive_simultaneous-minus-{baseline}": {
                metric: _summary(values) for metric, values in metrics.items()
            }
            for baseline, metrics in pooled_paired.items()
        },
        "simultaneous_validity_audit": {
            "tests": len(validity_tests),
            "familywise_alpha": 0.05,
            "bonferroni_per_test_alpha": family_alpha,
            "detected_excesses": sum(
                item["excess_p_value"] <= family_alpha for item in validity_tests
            ),
            "minimum_excess_p_value": validity_tests[0]["excess_p_value"],
            "most_extreme_tests": validity_tests[:20],
        },
    }


def run(root=DEFAULT_ROOT, force=False):
    root = Path(root).resolve()
    expected = DEFAULT_ROOT.resolve()
    if root != expected and expected not in root.parents:
        raise ValueError(f"root must be within {expected}")
    output = root / "aggregate_granularity_scaling.json.gz"
    if output.exists() and not force:
        raise FileExistsError(f"output exists; use --force: {output}")
    support_path = root / "support_law.json.gz"
    support = _read(support_path)
    payload = {
        "experiment": "p0_iclr2027_granularity_scaling_aggregate",
        "pilot": aggregate_mode(root, "pilot"),
        "confirm": aggregate_mode(root, "confirm"),
        "support_law_sha256": hashlib.sha256(support_path.read_bytes()).hexdigest(),
        "support_law_validation": support["validation"],
        "required_support": support["required_support"],
    }
    experiment._write_json_gzip(output, payload)
    print(f"wrote {output}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    run(arguments.root, arguments.force)
