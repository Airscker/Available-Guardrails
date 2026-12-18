"""Do availability planners sacrifice small boundary groups? (secondary, descriptive)

For each declared boundary group, record how often it receives any certified
service and what share of its deployment traffic is served, under support
balancing, the smallest-first rule, the availability planner, and the joint
predictive planner.  Groups are then split by planning traffic into the smallest
third and the largest third.  Uses the frozen planners unchanged; this analysis
was added after the confirmation run and is reported as descriptive.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bandit_tool.intent import cross_validated_power as cv
from bandit_tool.intent import power_frontier as base
from bandit_tool.boundary import development as dev
from bandit_tool.boundary import confirmation as pro
from bandit_tool.core import boundary_planning as rp
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths

ROOT = paths.ROOT
OUT = paths.RESULTS / "small_groups"
ARMS = ("support", "smallest_first", "direct", "joint_predictive")


def per_group(ds, correct, score, rows, mapping, certified, semantic, names):
    pred, sc = ds.predictions[rows], score[rows]
    served = np.zeros(len(rows), dtype=bool)
    unit_of = np.where(pred >= 0, mapping[np.maximum(pred, 0)], -1)
    for u, t in enumerate(certified):
        if t is not None:
            served |= (unit_of == u) & (sc >= rp.GRID[t])
    scen = np.array([semantic[p] if p >= 0 else "" for p in pred])
    out = {}
    for s in names:
        m = scen == s
        out[s] = dict(share=float(served[m].mean()) if m.any() else 0.0, any=bool(served[m].any()))
    return out


def task(spec):
    trace = ROOT / spec["trace"]
    semantic = spec["semantic"]
    ds = load_trace_dataset(trace, name=spec["name"])
    correct = ds.labels == ds.predictions
    groups = np.arange(int(ds.predictions.max()) + 1)
    names = sorted(set(semantic))
    evaluation = np.flatnonzero(ds.split == "eval")
    if len(evaluation) > 8000:
        evaluation = np.sort(np.random.default_rng(0).choice(evaluation, 8000, replace=False))
    res = {a: {s: [] for s in names} for a in ARMS}
    traffic = {s: [] for s in names}
    for split in range(30):
        sh = np.random.default_rng(split).permutation(evaluation)
        planning, cert, iid = sh[: len(sh) // 5], sh[len(sh) // 5: int(0.8 * len(sh))], sh[int(0.8 * len(sh)):]
        final, oof = dev.crossfit_planning_score(ds, planning, ("small-groups", spec["name"], split))
        arms, _, _ = dev.plan_arms(ds, correct, oof, planning, len(cert), spec["units"], semantic, groups)
        for s in names:
            traffic[s].append(float(np.mean([semantic[p] == s for p in ds.predictions[planning] if p >= 0])))
        for a in ARMS:
            arm = arms[a]
            chains = rp.unit_chains(ds.predictions, correct, final, cert, arm["mapping"], arm["starts"], dev.TAU)
            c = rp.certify(chains, arm["levels"], dev.DELTA, "bonferroni")
            for s, v in per_group(ds, correct, final, iid, arm["mapping"], c, semantic, names).items():
                res[a][s].append(v)
    q = {s: float(np.mean(v)) for s, v in traffic.items()}
    order = sorted(names, key=lambda s: q[s])
    third = max(1, len(order) // 3)
    out = {"spec": {k: v for k, v in spec.items() if k != "semantic"}, "traffic": q}
    for label, subset in (("smallest_third", order[:third]), ("largest_third", order[-third:])):
        out[label] = {a: dict(any_service=float(np.mean([x["any"] for s in subset for x in res[a][s]])),
                              served_share=float(np.mean([x["share"] for s in subset for x in res[a][s]])))
                      for a in ARMS}
    out["per_group"] = {a: {s: float(np.mean([x["any"] for x in res[a][s]])) for s in names} for a in ARMS}
    return out


def specs():
    out = []
    for arch, root in cv.TRACE_ROOTS.items():
        for seed in range(5):
            t = root / f"{arch}-hwu.model-seed-{seed}.jsonl"
            out.append(dict(dataset="hwu", architecture=arch, units=34, name=f"{arch}-hwu-{seed}-J34",
                            trace=str(t.relative_to(ROOT)),
                            semantic=base._hwu_scenarios(base._trace_class_names(t))))
            t = root / f"{arch}-clinc.model-seed-{seed}.jsonl"
            out.append(dict(dataset="clinc", architecture=arch, units=19, name=f"{arch}-clinc-{seed}-J19",
                            trace=str(t.relative_to(ROOT)), semantic=pro.clinc_semantic(t)))
    cifar = paths.MODELS / "cifar100" / "traces"
    for seed in range(5):
        t = cifar / f"resnet18-cifar100.model-seed-{seed}.jsonl"
        if t.exists() and "--cifar" in sys.argv:
            out.append(dict(dataset="cifar100", architecture="resnet18", units=38, name=f"resnet18-cifar100-{seed}-J38",
                            trace=str(t.relative_to(ROOT)), semantic=pro.cifar_semantic(t)))
    return out


def main():
    with ProcessPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(task, specs()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw.json").write_text(json.dumps(results, indent=1))
    summary = {}
    for r in results:
        key = f"{r['spec']['dataset']}|{r['spec']['architecture']}|J{r['spec']['units']}"
        for label in ("smallest_third", "largest_third"):
            for a in ARMS:
                for m in ("any_service", "served_share"):
                    summary.setdefault(key, {}).setdefault(label, {}).setdefault(a, {}).setdefault(m, []).append(r[label][a][m])
    for key in summary:
        for label in summary[key]:
            for a in summary[key][label]:
                for m, v in summary[key][label][a].items():
                    summary[key][label][a][m] = dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    for key, d in summary.items():
        for label in d:
            print(key, label, {a: (round(v["any_service"]["mean"], 3), round(v["served_share"]["mean"], 3)) for a, v in d[label].items()})


if __name__ == "__main__":
    main()
