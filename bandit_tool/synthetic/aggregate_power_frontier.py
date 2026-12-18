"""Aggregate the preregistered power-aware synthetic frontier confirmation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from bandit_tool.synthetic import power_frontier as experiment


ROOT = experiment.DEFAULT_OUTPUT_ROOT
OUTPUT = ROOT / "aggregate_power_frontier_synthetic.json.gz"
CELL_CSV = ROOT / "cell_level_frontier.csv"
TIE_TOLERANCE = 1e-6


def _read(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _write(path: Path, payload) -> None:
    encoded = (json.dumps(payload, sort_keys=True) + "\n").encode()
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "minimum": float(values.min()),
        "quantile_05": float(np.quantile(values, 0.05)),
        "quantile_25": float(np.quantile(values, 0.25)),
        "quantile_75": float(np.quantile(values, 0.75)),
        "quantile_95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def _mean(values):
    usable = [float(value) for value in values if value is not None]
    return float(np.mean(usable)) if usable else None


def _cell_rows(cell_payload):
    output = []
    for units in cell_payload["requested_unit_grid"]:
        key = str(units)
        model_level = {method: defaultdict(list) for method in experiment.METHODS}
        plan_level = {method: defaultdict(list) for method in experiment.METHODS}
        regrets = {method: [] for method in experiment.METHODS if method != "power_oracle"}
        absolute_regrets = {
            method: [] for method in experiment.METHODS if method != "power_oracle"
        }
        for plan in cell_payload["planning_rows"]:
            per_plan = {method: defaultdict(list) for method in experiment.METHODS}
            per_plan_regret = defaultdict(list)
            per_plan_absolute = defaultdict(list)
            for outcome in plan["outcomes"]:
                methods = outcome["methods"][key]
                oracle_coverage = float(methods["power_oracle"]["coverage"])
                for method in experiment.METHODS:
                    for metric in experiment.METRICS:
                        value = methods[method][metric]
                        if value is not None:
                            per_plan[method][metric].append(float(value))
                for method in regrets:
                    difference = oracle_coverage - float(methods[method]["coverage"])
                    per_plan_absolute[method].append(difference)
                    per_plan_regret[method].append(
                        difference / max(oracle_coverage, 1e-12)
                    )
            for method in experiment.METHODS:
                for metric in experiment.METRICS:
                    value = _mean(per_plan[method][metric])
                    if value is not None:
                        plan_level[method][metric].append(value)
                        model_level[method][metric].extend(per_plan[method][metric])
            for method in regrets:
                regrets[method].append(float(np.mean(per_plan_regret[method])))
                absolute_regrets[method].append(
                    float(np.mean(per_plan_absolute[method]))
                )
        methods = {
            method: {
                metric: _summary(plan_level[method][metric])
                for metric in experiment.METRICS
            }
            for method in experiment.METHODS
        }
        paired = {}
        plugin = plan_level["power_plugin"]["coverage"]
        for baseline in ("support_balanced", "equal_count", "random_grouping"):
            differences = np.asarray(plugin) - np.asarray(plan_level[baseline]["coverage"])
            paired[f"power_plugin-minus-{baseline}"] = {
                "coverage": _summary(differences),
                "wins": int(np.sum(differences > TIE_TOLERANCE)),
                "ties": int(np.sum(np.abs(differences) <= TIE_TOLERANCE)),
                "losses": int(np.sum(differences < -TIE_TOLERANCE)),
            }
        output.append({
            "cell_id": cell_payload["cell_id"],
            "cell": cell_payload["cell"],
            "requested_units": int(units),
            "plan_draws": len(cell_payload["planning_rows"]),
            "certification_draws_per_plan": len(cell_payload["planning_rows"][0]["outcomes"]),
            "methods": methods,
            "paired": paired,
            "oracle_regret": {
                method: _summary(values) for method, values in regrets.items()
            },
            "absolute_oracle_regret": {
                method: _summary(values) for method, values in absolute_regrets.items()
            },
        })
    return output


def _win_loss(rows, comparison):
    differences = np.asarray([
        row["paired"][comparison]["coverage"]["mean"] for row in rows
    ])
    return {
        "configuration_units": int(len(rows)),
        "wins": int(np.sum(differences > TIE_TOLERANCE)),
        "ties": int(np.sum(np.abs(differences) <= TIE_TOLERANCE)),
        "losses": int(np.sum(differences < -TIE_TOLERANCE)),
        "difference_distribution": _summary(differences),
    }


def _strata(rows, comparison):
    output = {}
    factors = ("n", "K", "traffic", "heterogeneity", "tau", "delta", "score")
    for factor in factors + ("requested_units",):
        levels = sorted({
            str(row["requested_units"] if factor == "requested_units" else row["cell"][factor])
            for row in rows
        })
        output[factor] = {}
        for level in levels:
            selected = [
                row for row in rows
                if str(row["requested_units"] if factor == "requested_units" else row["cell"][factor]) == level
            ]
            output[factor][level] = _win_loss(selected, comparison)
    return output


def run(root=ROOT):
    root = Path(root).resolve()
    if root != ROOT.resolve():
        raise ValueError(f"root must be {ROOT.resolve()}")
    if OUTPUT.exists() or CELL_CSV.exists():
        raise FileExistsError("refusing to overwrite aggregate outputs")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = sorted(root.glob("cell-*.json.gz"))
    if len(paths) != manifest["full_selected_cell_count"]:
        raise ValueError("canonical run must contain every preregistered cell")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if hashes != manifest["artifacts"]:
        raise ValueError("raw artifact hash mismatch")
    rows = []
    for path in paths:
        rows.extend(_cell_rows(_read(path)))
    comparisons = (
        "power_plugin-minus-support_balanced",
        "power_plugin-minus-equal_count",
        "power_plugin-minus-random_grouping",
    )
    overall = {comparison: _win_loss(rows, comparison) for comparison in comparisons}
    strata = {comparison: _strata(rows, comparison) for comparison in comparisons}
    regret = {
        method: _summary([
            row["oracle_regret"][method]["mean"] for row in rows
        ])
        for method in ("power_plugin", "support_balanced", "equal_count", "random_grouping")
    }
    absolute_regret = {
        method: _summary([
            row["absolute_oracle_regret"][method]["mean"] for row in rows
        ])
        for method in ("power_plugin", "support_balanced", "equal_count", "random_grouping")
    }
    primary = "power_plugin-minus-support_balanced"
    worst = sorted(
        rows,
        key=lambda row: row["paired"][primary]["coverage"]["mean"],
    )[:25]
    false_audit = {}
    for method in experiment.METHODS:
        rates = [row["methods"][method]["false_certification"]["mean"] for row in rows]
        false_audit[method] = _summary(rates)
    payload = {
        "experiment": "iclr2027_power_aware_synthetic_frontier_aggregate",
        "independent_unit": "planning_draw_with_configuration_heterogeneity_reported_separately",
        "cells": len(paths),
        "cell_by_requested_unit_rows": len(rows),
        "tie_tolerance": TIE_TOLERANCE,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "raw_artifact_set_sha256": hashlib.sha256(
            "".join(f"{name}:{digest}\n" for name, digest in sorted(hashes.items())).encode()
        ).hexdigest(),
        "overall_win_loss": overall,
        "factor_strata": strata,
        "oracle_regret": regret,
        "absolute_oracle_regret": absolute_regret,
        "false_certification_audit": false_audit,
        "worst_plugin_minus_support_cells": worst,
        "cell_rows": rows,
    }
    _write(OUTPUT, payload)
    with CELL_CSV.open("w", newline="") as handle:
        fieldnames = [
            "cell_id", "n", "K", "traffic", "heterogeneity", "tau", "delta",
            "score", "requested_units", "plugin_coverage", "support_coverage",
            "paired_coverage", "plugin_oracle_regret", "support_oracle_regret",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "cell_id": row["cell_id"],
                **{factor: row["cell"][factor] for factor in (
                    "n", "K", "traffic", "heterogeneity", "tau", "delta", "score"
                )},
                "requested_units": row["requested_units"],
                "plugin_coverage": row["methods"]["power_plugin"]["coverage"]["mean"],
                "support_coverage": row["methods"]["support_balanced"]["coverage"]["mean"],
                "paired_coverage": row["paired"][primary]["coverage"]["mean"],
                "plugin_oracle_regret": row["oracle_regret"]["power_plugin"]["mean"],
                "support_oracle_regret": row["oracle_regret"]["support_balanced"]["mean"],
            })
    print(json.dumps({
        "output": str(OUTPUT),
        "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "cell_csv": str(CELL_CSV),
        "cell_csv_sha256": hashlib.sha256(CELL_CSV.read_bytes()).hexdigest(),
    }, indent=2))
    return payload


if __name__ == "__main__":
    run()
