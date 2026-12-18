"""Exploratory matched-pool replay with explicit semantic constraints."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from bandit_tool.intent import power_frontier as base
from bandit_tool.intent import cross_validated_power as cv
from bandit_tool.applications import safety_gate as domains
from bandit_tool.synthetic import selection_mechanism as mechanism
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths

ROOT = paths.ROOT
OUTPUT = paths.RESULTS / "constrained_replay"


def constrained_map(order, support, semantic, units, equal=False):
    """Allocate at least one unit per scenario, then split only within it."""
    blocks = [np.array([g for g in order if semantic[g] == name]) for name in sorted(set(semantic))]
    allocations = np.ones(len(blocks), dtype=int)
    while allocations.sum() < units:
        eligible = [i for i, b in enumerate(blocks) if allocations[i] < len(b)]
        if not eligible:
            raise ValueError("too many units")
        weights = [len(b) if equal else float(support[b].sum()) for b in blocks]
        chosen = max(eligible, key=lambda i: (weights[i] / allocations[i], -i))
        allocations[chosen] += 1
    mapping = np.empty(len(order), dtype=int)
    offset = 0
    for b, j in zip(blocks, allocations):
        local_order = np.arange(len(b))
        local = base._equal_count_mapping(local_order, j) if equal else base._balanced_support_mapping(local_order, support[b], j)
        mapping[b] = local + offset
        offset += j
    return mapping


def build_pool(dataset, construction, score, n_cert, units, seed_parts, semantic=None):
    groups = np.arange(int(dataset.predictions.max()) + 1)
    order = base.frontier.reliability_order(dataset.predictions, dataset.labels == dataset.predictions,
                                           score, construction, groups)
    support = np.array([np.sum(dataset.predictions[construction] == g) for g in groups])
    def mapping(order, equal=False):
        if semantic is not None:
            return constrained_map(order, support, semantic, units, equal)
        return base._equal_count_mapping(order, units) if equal else base._balanced_support_mapping(order, support, units)
    plugin = base._plugin_plan(dataset, construction, score, n_cert, units, semantic)
    maps = [mapping(order), mapping(order, True), np.asarray(plugin.mapping)]
    for i in range(5):
        maps.append(mapping(np.random.default_rng(base._stable_seed(*seed_parts, i)).permutation(groups)))
    for m in maps:
        if semantic is not None:
            assert all(len({semantic[g] for g in np.flatnonzero(m == u)}) == 1 for u in range(units))
    return [(m, base._best_starts(dataset, construction, score, m, n_cert)) for m in maps]


def run_task(spec):
    started = time.monotonic()
    dataset = load_trace_dataset(Path(spec["trace"]), name=spec["name"])
    semantic = base._hwu_scenarios(base._trace_class_names(Path(spec["trace"]))) if spec.get("semantic") else None
    evaluation = np.flatnonzero(dataset.split == "eval")
    if len(evaluation) > 8000:
        evaluation = np.sort(np.random.default_rng(0).choice(evaluation, 8000, replace=False))
    base.TAU = spec["tau"]
    rows = []
    for split in range(10):
        shuffled = np.random.default_rng(split).permutation(evaluation)
        planning = shuffled[:len(shuffled) // 5]
        certification = shuffled[len(shuffled) // 5:int(.8 * len(shuffled))]
        iid = shuffled[int(.8 * len(shuffled)):]
        construction, selection = cv._split_planning(planning, "mechanism-real", spec["name"], split)
        cs = base.allocation._fit_score(dataset, construction, "qhat")
        fs = base.allocation._fit_score(dataset, planning, "qhat")
        pool = build_pool(dataset, construction, cs, len(certification), spec["units"], (spec["name"], split), semantic)
        held = [cv._score_frozen_plan(dataset, selection, cs, m, t, len(certification)) for m, t in pool]
        reused = [cv._score_frozen_plan(dataset, construction, cs, m, t, len(certification)) for m, t in pool]
        choices = {"support": 0, "direct": 2, "heldout_all": mechanism.first_best(held),
                   "heldout_random5": mechanism.first_best(held, range(3, 8)),
                   "construction_select": mechanism.first_best(reused)}
        outcomes, refitted = [], []
        for m, t in pool:
            outcomes.append(base._certify_and_evaluate(dataset, planning, certification, iid, iid, cs, m, t))
            starts = base._best_starts(dataset, planning, fs, m, len(certification))
            refitted.append(base._certify_and_evaluate(dataset, planning, certification, iid, iid, fs, m, starts))
        metrics = {name: outcomes[i]["iid_eval_mixture"] for name, i in choices.items()}
        for name, i in choices.items():
            metrics[name + "_refit"] = refitted[i]["iid_eval_mixture"]
        for name, ids in (("uniform_all", range(8)), ("uniform_random", range(3, 8))):
            metrics[name] = {"coverage": float(np.mean([outcomes[i]["iid_eval_mixture"]["coverage"] for i in ids]))}
        rows.append({"resplit": split, "choices": choices, "selection_scores": held,
                     "maps": [m.tolist() for m, _ in pool], "starts": [list(t) for _, t in pool],
                     "methods": metrics, "candidate_outcomes": outcomes, "refitted_outcomes": refitted,
                     "roles": {name: {"count": len(ids), "id_sha256": base.hashlib.sha256(
                         "\n".join(dataset.record_ids[i] for i in ids).encode()).hexdigest()}
                         for name, ids in (("construction", construction), ("selection", selection),
                                           ("certification", certification), ("iid", iid))}})
    return {"spec": spec, "source_trace_sha256": dataset.source_sha256, "rows": rows,
            "wall_seconds": time.monotonic() - started}


def tasks():
    result = []
    for spec, units in zip(domains.DOMAINS, (3, 3, 3, 5)):
        result.append(dict(name=spec["key"], trace=str(domains.TRACE_DIR / spec["trace"]),
                           tau=spec["headline_tau"], units=units, semantic=False))
    for arch, root in cv.TRACE_ROOTS.items():
        for seed in range(5):
            for units in (21, 34):
                result.append(dict(name=f"{arch}-hwu-{seed}-J{units}", architecture=arch, model_seed=seed,
                                   trace=str(root / f"{arch}-hwu.model-seed-{seed}.jsonl"),
                                   tau=.9, units=units, semantic=True))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    a = parser.parse_args()
    output = a.output
    if output.exists():
        raise FileExistsError(output)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run_task, tasks()))
    output.mkdir(parents=True)
    summaries = []
    for p in results:
        base._write(output / (p["spec"]["name"] + ".json.gz"), p)
        summaries.append({"spec": p["spec"], "means": {name: float(np.mean([r["methods"][name]["coverage"] for r in p["rows"]])) for name in p["rows"][0]["methods"]},
                          "per_resplit": {name: [r["methods"][name]["coverage"] for r in p["rows"]] for name in p["rows"][0]["methods"]}})
    payload = {"study": "exploratory fixed-trace matched-candidate analysis", "summaries": summaries,
               "metadata": {"revision": mechanism.source_revision(),
                            "script_sha256": base._sha256(__file__),
                            "wall_seconds": time.monotonic() - began, "workers": a.workers, "python": platform.python_version(),
                            "raw_sha256": {p.name: base._sha256(p) for p in output.glob("*.json.gz")}}}
    base._write(output / "aggregate.json.gz", payload)
    print(json.dumps([{ "name": p["spec"]["name"], "means": p["means"]} for p in summaries], indent=2))


if __name__ == "__main__":
    main()
