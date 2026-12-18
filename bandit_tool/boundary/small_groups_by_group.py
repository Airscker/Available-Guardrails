"""Group-by-group view of the small-group analysis (secondary, descriptive).

The small-group summary averages service over the smallest third of boundary
groups.  This script reads the saved per-group outcomes of that run
(``results/small_groups/raw.json``, unchanged) and compares every
individual declared group with support balancing.  For each group, the
probability of receiving any certified service is averaged over thirty resplits
and five trained models; a group gains or loses when that mean rises or falls.
A group is never served when neither design gives it any certified service.
Groups are ranked by mean planning traffic over models and resplits.  No
planner is rerun.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from bandit_tool import paths

RAW = paths.RESULTS / "small_groups" / "raw.json"
OUT = paths.RESULTS / "small_groups_by_group"
ARMS = ("direct", "joint_predictive", "smallest_first")
TOL = 1e-9


def counts(diff, groups, value, support):
    gain = sum(diff[g] > TOL for g in groups)
    loss = sum(diff[g] < -TOL for g in groups)
    worst = min(diff[g] for g in groups)
    never = sum(value[g] <= TOL and support[g] <= TOL for g in groups)
    return dict(groups=len(groups), gain=int(gain), unchanged=int(len(groups) - gain - loss), loss=int(loss),
                never_served=int(never), largest_fall=float(min(worst, 0.0)))


def main():
    raw = json.loads(RAW.read_text())
    cells = defaultdict(list)
    for r in raw:
        s = r["spec"]
        cells[f"{s['dataset']}|{s['architecture']}|J{s['units']}"].append(r)
    summary = {}
    for key, runs in sorted(cells.items()):
        names = sorted(runs[0]["per_group"]["support"])
        traffic = {g: float(np.mean([r["traffic"][g] for r in runs])) for g in names}
        order = sorted(names, key=lambda g: traffic[g])
        small = order[: max(1, len(order) // 3)]
        support = {g: float(np.mean([r["per_group"]["support"][g] for r in runs])) for g in names}
        entry = dict(models=len(runs), smallest_third_groups=small, traffic=traffic, support=support, arms={})
        for arm in ARMS:
            value = {g: float(np.mean([r["per_group"][arm][g] for r in runs])) for g in names}
            diff = {g: value[g] - support[g] for g in names}
            entry["arms"][arm] = dict(all=counts(diff, names, value, support),
                                      smallest_third=counts(diff, small, value, support),
                                      any_service=value, minus_support=diff)
        summary[key] = entry
    totals = {}
    for arm in ARMS:
        for scope in ("all", "smallest_third"):
            rows = [summary[k]["arms"][arm][scope] for k in summary]
            totals.setdefault(arm, {})[scope] = dict(
                groups=sum(r["groups"] for r in rows), gain=sum(r["gain"] for r in rows),
                unchanged=sum(r["unchanged"] for r in rows), loss=sum(r["loss"] for r in rows),
                never_served=sum(r["never_served"] for r in rows),
                largest_fall=min(r["largest_fall"] for r in rows))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(dict(cells=summary, totals=totals), indent=1, sort_keys=True))
    for key, entry in summary.items():
        for arm in ARMS:
            a = entry["arms"][arm]
            print(key, arm, "all", a["all"], "small", a["smallest_third"])
    print(json.dumps(totals, indent=1))


if __name__ == "__main__":
    main()
