"""Aggregate the preregistered confirmation and apply its frozen decision rule.

A hypothesis is supported in a cell (dataset x architecture x granularity) when
the mean model-level effect is positive and at least four of five models are
positive.  Five or six supported cells of six: confirmed; three or four:
partially confirmed; otherwise not confirmed.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

from bandit_tool.boundary import aggregate_development as dev
from bandit_tool import paths

DEFAULT = paths.RESULTS / "boundary_confirmation"
HYPOTHESES = {
    "H1 direct minus support": ("direct", "support"),
    "H2 smallest_first minus support": ("smallest_first", "support"),
    "H3 support_budget_predictive minus support": ("support_budget_predictive", "support"),
    "H4 joint_predictive minus support": ("joint_predictive", "support"),
    "H5 joint_predictive minus direct_predictive": ("joint_predictive", "direct_predictive"),
    "descriptive joint_predictive minus smallest_first": ("joint_predictive", "smallest_first"),
}


def load(dataset_dir):
    out = []
    for p in sorted(dataset_dir.glob("partB-*.json.gz")):
        with gzip.open(p, "rt") as f:
            out.append(json.load(f))
    return out


def cells_for(tasks, a, b, mode="crossfit", proc="bonferroni"):
    rows = dev.describe(dev.model_effects(
        tasks, lambda r: r[mode][a][proc]["coverage"] - r[mode][b][proc]["coverage"]))
    for row in rows:
        row["supported"] = bool(row["mean"] > 0 and row["positive"] >= 4)
    return rows


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    summary = {"datasets": {}, "decision": {}}
    pooled = {h: [] for h in HYPOTHESES}
    for dataset_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        tasks = load(dataset_dir)
        if not tasks:
            continue
        ds = {"part_b": dev.part_b_summary(tasks), "hypotheses": {}, "secondary_in_sample": {},
              "secondary_procedures": {}}
        for h, (a, b) in HYPOTHESES.items():
            ds["hypotheses"][h] = cells_for(tasks, a, b)
            ds["secondary_in_sample"][h] = cells_for(tasks, a, b, mode="in_sample")
            for proc in ("sidak", "graph", "holm_start"):
                ds["secondary_procedures"][f"{h} [{proc}]"] = cells_for(tasks, a, b, proc=proc)
            pooled[h] += [dict(dataset=dataset_dir.name, **c) for c in ds["hypotheses"][h]]
        summary["datasets"][dataset_dir.name] = ds
    for h, cells in pooled.items():
        n = sum(c["supported"] for c in cells)
        if h.startswith("descriptive"):
            verdict = "descriptive"
        elif n >= 5:
            verdict = "confirmed on untouched data"
        elif n >= 3:
            verdict = "partially confirmed"
        else:
            verdict = "not confirmed"
        summary["decision"][h] = dict(supported_cells=n, cells=len(cells), verdict=verdict)
    (root / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps(summary["decision"], indent=1))


if __name__ == "__main__":
    main()
