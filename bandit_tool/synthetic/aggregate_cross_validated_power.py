"""Aggregate the untouched cross-validated power confirmation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.synthetic import cross_validated_power as experiment
from bandit_tool.synthetic import power_frontier as parent


ROOT = experiment.DEFAULT_OUTPUT_ROOT
OUTPUT = ROOT / "aggregate_cross_validated_power_synthetic.json.gz"
CELL_CSV = ROOT / "cell_level_cross_validated_frontier.csv"
TIE_TOLERANCE = 1e-6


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
    return {
        "n": int(len(values)), "mean": float(values.mean()),
        "median": float(np.median(values)), "std": float(values.std()),
        "minimum": float(values.min()), "quantile_05": float(np.quantile(values, .05)),
        "quantile_25": float(np.quantile(values, .25)),
        "quantile_75": float(np.quantile(values, .75)),
        "quantile_95": float(np.quantile(values, .95)), "maximum": float(values.max()),
    }


def _cell_rows(payload):
    rows = []
    for units in payload["requested_unit_grid"]:
        key = str(units)
        plan_metrics = {method: defaultdict(list) for method in experiment.METHODS}
        absolute_regret = {
            method: [] for method in experiment.METHODS if method != "power_oracle"
        }
        selections = Counter()
        for plan in payload["planning_rows"]:
            selections[plan["plans"][key]["power_cross_validated"]["selected_candidate_family"]] += 1
            within = {method: defaultdict(list) for method in experiment.METHODS}
            within_regret = defaultdict(list)
            for outcome in plan["outcomes"]:
                methods = outcome["methods"][key]
                oracle = float(methods["power_oracle"]["coverage"])
                for method in experiment.METHODS:
                    for metric in parent.METRICS:
                        value = methods[method][metric]
                        if value is not None:
                            within[method][metric].append(float(value))
                    if method != "power_oracle":
                        within_regret[method].append(
                            oracle - float(methods[method]["coverage"])
                        )
            for method in experiment.METHODS:
                for metric in parent.METRICS:
                    if within[method][metric]:
                        plan_metrics[method][metric].append(
                            float(np.mean(within[method][metric]))
                        )
                if method != "power_oracle":
                    absolute_regret[method].append(
                        float(np.mean(within_regret[method]))
                    )
        methods = {
            method: {
                metric: _summary(values)
                for metric, values in plan_metrics[method].items()
            }
            for method in experiment.METHODS
        }
        paired = {}
        cross = np.asarray(plan_metrics["power_cross_validated"]["coverage"])
        for baseline in (
            "support_balanced", "power_plugin", "equal_count", "random_grouping"
        ):
            differences = cross - np.asarray(plan_metrics[baseline]["coverage"])
            paired[f"power_cross_validated-minus-{baseline}"] = {
                "coverage": _summary(differences),
                "wins": int(np.sum(differences > TIE_TOLERANCE)),
                "ties": int(np.sum(np.abs(differences) <= TIE_TOLERANCE)),
                "losses": int(np.sum(differences < -TIE_TOLERANCE)),
            }
        rows.append({
            "cell_id": payload["cell_id"], "cell": payload["cell"],
            "requested_units": int(units), "methods": methods,
            "paired": paired,
            "absolute_oracle_regret": {
                method: _summary(values) for method, values in absolute_regret.items()
            },
            "candidate_selection_counts": dict(selections),
        })
    return rows


def _win_loss(rows, comparison):
    values = np.asarray([
        row["paired"][comparison]["coverage"]["mean"] for row in rows
    ])
    return {
        "configuration_units": len(rows),
        "wins": int(np.sum(values > TIE_TOLERANCE)),
        "ties": int(np.sum(np.abs(values) <= TIE_TOLERANCE)),
        "losses": int(np.sum(values < -TIE_TOLERANCE)),
        "difference_distribution": _summary(values),
    }


def run(root=ROOT):
    root = Path(root).resolve()
    if root != ROOT.resolve():
        raise ValueError(f"root must be {ROOT.resolve()}")
    if OUTPUT.exists() or CELL_CSV.exists():
        raise FileExistsError("refusing to overwrite cross-validated aggregates")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = sorted(root.glob("cell-*.json.gz"))
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if len(paths) != manifest["full_selected_cell_count"] or hashes != manifest["artifacts"]:
        raise ValueError("cross-validated raw artifact set is incomplete or changed")
    rows = []
    for path in paths:
        rows.extend(_cell_rows(_read(path)))
    endpoints = [
        row for row in rows
        if row["requested_units"] in {1, row["cell"]["K"]}
    ]
    non_endpoints = [
        row for row in rows
        if row["requested_units"] not in {1, row["cell"]["K"]}
    ]
    comparisons = (
        "power_cross_validated-minus-support_balanced",
        "power_cross_validated-minus-power_plugin",
        "power_cross_validated-minus-equal_count",
        "power_cross_validated-minus-random_grouping",
    )
    overall = {comparison: _win_loss(rows, comparison) for comparison in comparisons}
    non_endpoint = {
        comparison: _win_loss(non_endpoints, comparison) for comparison in comparisons
    }
    primary = comparisons[0]
    k500 = _win_loss(
        [row for row in non_endpoints if row["cell"]["K"] == 500], primary
    )
    factor_strata = {}
    for factor in ("K", "score", "requested_units"):
        factor_strata[factor] = {}
        levels = sorted({
            str(row["requested_units"] if factor == "requested_units" else row["cell"][factor])
            for row in non_endpoints
        })
        for level in levels:
            selected = [
                row for row in non_endpoints
                if str(row["requested_units"] if factor == "requested_units" else row["cell"][factor]) == level
            ]
            factor_strata[factor][level] = _win_loss(selected, primary)
    regret = {
        method: _summary([
            row["absolute_oracle_regret"][method]["mean"] for row in non_endpoints
        ])
        for method in (
            "power_cross_validated", "power_plugin", "support_balanced",
            "equal_count", "random_grouping",
        )
    }
    selections = Counter()
    for row in rows:
        selections.update(row["candidate_selection_counts"])
    validity_tests = []
    for row in rows:
        summary = row["methods"]["power_cross_validated"]["false_certification"]
        trials = summary["n"] * parent.CERTIFICATION_DRAWS
        events = int(round(summary["mean"] * trials))
        nominal = float(row["cell"]["delta"])
        validity_tests.append({
            "cell_id": row["cell_id"], "requested_units": row["requested_units"],
            "events": events, "trials": trials, "nominal_delta": nominal,
            "excess_p_value": float(binom.sf(events - 1, trials, nominal)) if events else 1.0,
        })
    corrected_alpha = 0.05 / len(validity_tests)
    validity_excesses = sum(
        row["excess_p_value"] <= corrected_alpha for row in validity_tests
    )
    gate = {
        "positive_non_endpoint_median": non_endpoint[primary]["difference_distribution"]["median"] > 0,
        "k500_mean_at_least_minus_0_01": k500["difference_distribution"]["mean"] >= -0.01,
        "k500_wins_exceed_losses": k500["wins"] > k500["losses"],
        "lower_median_regret_than_support": regret["power_cross_validated"]["median"] < regret["support_balanced"]["median"],
        "coverage_better_than_direct_plugin": non_endpoint[comparisons[1]]["difference_distribution"]["median"] > 0,
        "regret_better_than_direct_plugin": regret["power_cross_validated"]["median"] < regret["power_plugin"]["median"],
        "no_bonferroni_detected_validity_excess": validity_excesses == 0,
    }
    gate["passes_nonvalidity_conditions"] = all(gate.values())
    payload = {
        "experiment": "iclr2027_cross_validated_power_synthetic_aggregate",
        "cells": len(paths), "cell_by_requested_unit_rows": len(rows),
        "non_endpoint_rows": len(non_endpoints), "tie_tolerance": TIE_TOLERANCE,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "overall_win_loss": overall, "non_endpoint_win_loss": non_endpoint,
        "k500_primary": k500, "factor_strata": factor_strata,
        "absolute_oracle_regret": regret,
        "candidate_selection_counts": dict(selections),
        "simultaneous_validity_audit": {
            "tests": len(validity_tests),
            "bonferroni_per_test_alpha": corrected_alpha,
            "detected_excesses": validity_excesses,
            "minimum_excess_p_value": min(row["excess_p_value"] for row in validity_tests),
            "most_extreme": sorted(validity_tests, key=lambda row: row["excess_p_value"])[:25],
        },
        "preregistered_gate": gate,
        "worst_primary_cells": sorted(
            non_endpoints,
            key=lambda row: row["paired"][primary]["coverage"]["mean"],
        )[:25],
        "cell_rows": rows,
    }
    _write(OUTPUT, payload)
    with CELL_CSV.open("w", newline="") as handle:
        fields = [
            "cell_id", "n", "K", "traffic", "heterogeneity", "tau", "delta",
            "score", "requested_units", "cross_coverage", "support_coverage",
            "direct_plugin_coverage", "cross_minus_support",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "cell_id": row["cell_id"],
                **{key: row["cell"][key] for key in (
                    "n", "K", "traffic", "heterogeneity", "tau", "delta", "score"
                )},
                "requested_units": row["requested_units"],
                "cross_coverage": row["methods"]["power_cross_validated"]["coverage"]["mean"],
                "support_coverage": row["methods"]["support_balanced"]["coverage"]["mean"],
                "direct_plugin_coverage": row["methods"]["power_plugin"]["coverage"]["mean"],
                "cross_minus_support": row["paired"][primary]["coverage"]["mean"],
            })
    print(json.dumps({
        "output": str(OUTPUT), "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "cell_csv": str(CELL_CSV), "cell_csv_sha256": hashlib.sha256(CELL_CSV.read_bytes()).hexdigest(),
        "gate": gate,
    }, indent=2))
    return payload


if __name__ == "__main__":
    run()
