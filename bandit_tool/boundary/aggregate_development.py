"""Summaries of the HWU development study, with the trained model as the unit.

Each effect is first averaged over resplits within one trained model; the five
model-level effects per architecture and granularity are then reported with
their mean, minimum, maximum, and sign count.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from bandit_tool import paths

DEFAULT = paths.RESULTS / "boundary_development"
PROCS = ("bonferroni", "sidak", "graph", "holm_start")


def load(root):
    out = {"A": [], "B": []}
    for p in sorted(root.glob("part*.json.gz")):
        with gzip.open(p, "rt") as f:
            r = json.load(f)
        out[r["part"]].append(r)
    return out


def model_effects(tasks, value):
    """{(arch, J): [five model-level means]} for a per-record scalar function."""
    cells = {}
    for t in tasks:
        s = t["spec"]
        vals = [value(r) for r in t["records"]]
        vals = [v for v in vals if v is not None]
        cells.setdefault((s["architecture"], s["units"]), []).append(float(np.mean(vals)))
    return cells


def describe(cells):
    rows = []
    for (arch, J), v in sorted(cells.items()):
        v = np.array(v)
        rows.append(dict(architecture=arch, units=J, mean=float(v.mean()), min=float(v.min()),
                         max=float(v.max()), positive=int((v > 1e-12).sum()), models=len(v)))
    return rows


def part_a_summary(tasks):
    arms = list(tasks[0]["records"][0]["results"].keys())
    out = {"coverage": {}, "effects": {}, "procedures": {}, "singleton_traffic": {}}
    for arm in arms:
        out["coverage"][arm] = describe(model_effects(tasks, lambda r: r["results"][arm]["bonferroni"]["coverage"]))
        out["singleton_traffic"][arm] = describe(model_effects(
            tasks, lambda r: r["results"][arm]["singleton_traffic_share"]))
    for arm in arms:
        if arm != "support":
            out["effects"][f"{arm} minus support"] = describe(model_effects(
                tasks, lambda r: r["results"][arm]["bonferroni"]["coverage"] - r["results"]["support"]["bonferroni"]["coverage"]))
    out["effects"]["direct minus smallest_counts_support_grouping"] = describe(model_effects(
        tasks, lambda r: r["results"]["direct"]["bonferroni"]["coverage"]
        - r["results"]["smallest_counts_support_grouping"]["bonferroni"]["coverage"]))
    for proc in PROCS:
        out["procedures"][proc] = {}
        for arm in ("support", "direct", "heldout_all", "heldout_random5", "smallest_counts_support_grouping"):
            out["procedures"][proc][arm] = describe(model_effects(
                tasks, lambda r: r["results"][arm][proc]["coverage"]))
        for arm in ("direct", "heldout_all", "smallest_counts_support_grouping"):
            out["procedures"][proc][f"{arm} minus support"] = describe(model_effects(
                tasks, lambda r: r["results"][arm][proc]["coverage"] - r["results"]["support"][proc]["coverage"]))
    for proc in ("sidak", "graph", "holm_start"):
        for arm in ("support", "direct"):
            out["procedures"][f"{proc} minus bonferroni, {arm}"] = describe(model_effects(
                tasks, lambda r: r["results"][arm][proc]["coverage"] - r["results"][arm]["bonferroni"]["coverage"]))
    return out


def part_b_summary(tasks):
    out = {}
    for mode in ("in_sample", "crossfit"):
        arms = list(tasks[0]["records"][0][mode].keys())
        m = {"coverage": {}, "minus_support": {}, "calibration": {}, "procedures": {}, "scenario": {}}
        for arm in arms:
            m["coverage"][arm] = describe(model_effects(tasks, lambda r: r[mode][arm]["bonferroni"]["coverage"]))
            if arm != "support":
                m["minus_support"][arm] = describe(model_effects(
                    tasks, lambda r: r[mode][arm]["bonferroni"]["coverage"] - r[mode]["support"]["bonferroni"]["coverage"]))
            m["calibration"][arm] = dict(
                projected_minus_realized_start=describe(model_effects(
                    tasks, lambda r: r[mode][arm]["projected"] - r[mode][arm]["start_only_bonferroni_realized"])),
                lower10_covers=describe(model_effects(
                    tasks, lambda r: float(r[mode][arm]["start_only_bonferroni_realized"] >= r[mode][arm]["posterior_lower10_start"]))),
                abandoned_units=describe(model_effects(tasks, lambda r: r[mode][arm]["abandoned_units"])))
            m["scenario"][arm] = dict(
                balanced=describe(model_effects(tasks, lambda r: r[mode][arm]["bonferroni"]["balanced_coverage"])),
                served=describe(model_effects(tasks, lambda r: r[mode][arm]["bonferroni"]["scenarios_with_service"])),
                half=describe(model_effects(tasks, lambda r: r[mode][arm]["bonferroni"]["scenarios_half_served"])))
            for proc in PROCS[1:]:
                m["procedures"][f"{arm}: {proc} minus bonferroni"] = describe(model_effects(
                    tasks, lambda r: r[mode][arm][proc]["coverage"] - r[mode][arm]["bonferroni"]["coverage"]))
        m["balanced_map_differs_from_direct"] = float(np.mean([
            r[mode]["direct_scenario_balanced"]["map_sha"] != r[mode]["direct"]["map_sha"]
            for t in tasks for r in t["records"]]))
        for a, b in (("joint_predictive", "direct_predictive"), ("joint_predictive", "joint"),
                     ("direct_predictive", "direct"), ("support_budget_predictive", "support_budget"),
                     ("joint_predictive", "smallest_first"), ("direct", "smallest_first"),
                     ("direct_then_budget_predictive", "direct_predictive")):
            m["minus_support"][f"{a} minus {b}"] = describe(model_effects(
                tasks, lambda r: r[mode][a]["bonferroni"]["coverage"] - r[mode][b]["bonferroni"]["coverage"]))
        out[mode] = m
    crossfit_gain = {}
    for arm in tasks[0]["records"][0]["crossfit"].keys():
        crossfit_gain[arm] = describe(model_effects(
            tasks, lambda r: r["crossfit"][arm]["bonferroni"]["coverage"] - r["in_sample"][arm]["bonferroni"]["coverage"]))
    out["crossfit_minus_in_sample"] = crossfit_gain
    fc = {}
    for arm in tasks[0]["records"][0]["heldout_forecast"].keys():
        fc[arm] = dict(
            forecast_minus_realized=describe(model_effects(
                tasks, lambda r: r["heldout_forecast"][arm]["forecast_mean"] - r["heldout_forecast"][arm]["realized_start"])),
            in_sample_minus_realized=describe(model_effects(
                tasks, lambda r: r["heldout_forecast"][arm]["in_sample_projected"] - r["heldout_forecast"][arm]["realized_start"])),
            lower10_covers=describe(model_effects(
                tasks, lambda r: float(r["heldout_forecast"][arm]["realized_start"] >= r["heldout_forecast"][arm]["forecast_lower10"]))),
            lower05_covers=describe(model_effects(
                tasks, lambda r: float(r["heldout_forecast"][arm]["realized_start"] >= r["heldout_forecast"][arm]["forecast_lower05"]))),
            realized_coverage=describe(model_effects(tasks, lambda r: r["heldout_forecast"][arm]["realized_coverage"])))
    out["heldout_forecast"] = fc
    return out


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    data = load(root)
    summary = {"part_a": part_a_summary(data["A"]), "part_b": part_b_summary(data["B"])}
    (root / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    print("wrote", root / "summary.json")


if __name__ == "__main__":
    main()
