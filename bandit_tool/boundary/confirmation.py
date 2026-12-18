"""Preregistered confirmation of constrained planning and level allocation.

Runs the frozen protocol of ``boundary.development.run_protocol`` unchanged on
two evaluations that played no part in developing it:

* CLINC150 with its ten official domains as fixed reporting boundaries, using the
  ten existing intent models (constrained planning and level allocation were
  never run on these traces);
* CIFAR-100 with its twenty official superclasses as fixed boundaries, using five
  newly trained ResNet-18 models.

The arms, granularities, roles, and decision rule were fixed before execution;
the SHA-256 of every protocol source is recorded in the output manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bandit_tool.intent import cross_validated_power as cv
from bandit_tool.intent import power_frontier as base
from bandit_tool.boundary import development as dev
from bandit_tool import paths

ROOT = paths.ROOT
OUTPUT = paths.RESULTS / "boundary_confirmation"
CLINC_DOMAINS = paths.DATA / "clinc_domains.json"
CIFAR_SUPER = paths.DATA / "cifar100" / "superclasses.json"
CIFAR_TRACES = paths.MODELS / "cifar100" / "traces"
RESPLITS = range(30)


def units_for(boundaries):
    return (round(1.15 * boundaries), round(1.9 * boundaries))


def clinc_semantic(trace):
    domains = json.loads(CLINC_DOMAINS.read_text())
    inverse = {intent: domain for domain, intents in domains.items() for intent in intents}
    return tuple(inverse[name] for name in base._trace_class_names(trace))


def cifar_semantic(trace):
    mapping = json.loads(CIFAR_SUPER.read_text())
    return tuple(mapping[name] for name in base._trace_class_names(trace))


def tasks(dataset):
    out = []
    if dataset == "clinc":
        for arch, root in cv.TRACE_ROOTS.items():
            for seed in range(5):
                for units in units_for(10):
                    out.append(dict(dataset="clinc", architecture=arch, model_seed=seed, units=units,
                                    name=f"{arch}-clinc-{seed}-J{units}",
                                    trace=str((root / f"{arch}-clinc.model-seed-{seed}.jsonl").relative_to(ROOT))))
    elif dataset == "cifar100":
        for seed in range(5):
            for units in units_for(20):
                out.append(dict(dataset="cifar100", architecture="resnet18", model_seed=seed, units=units,
                                name=f"resnet18-cifar100-{seed}-J{units}",
                                trace=str((CIFAR_TRACES / f"resnet18-cifar100.model-seed-{seed}.jsonl").relative_to(ROOT))))
    else:
        raise ValueError(dataset)
    return out


def run_task(spec):
    began = time.monotonic()
    trace = ROOT / spec["trace"]
    semantic = clinc_semantic(trace) if spec["dataset"] == "clinc" else cifar_semantic(trace)
    records = dev.run_protocol(trace, spec["name"], semantic, spec["units"], RESPLITS, "rebuttal-prospective")
    return {"part": "B", "spec": spec, "records": records, "wall_seconds": time.monotonic() - began,
            "trace_sha256": base._sha256(trace)}


def sources():
    names = ("boundary/confirmation.py", "boundary/development.py", "core/boundary_planning.py",
             "core/availability.py", "intent/power_frontier.py", "core/label_allocation.py",
             "core/matched_certification.py", "intent/cross_validated_power.py", "core/traces.py",
             "tracegen/cifar100.py")
    return {n: hashlib.sha256((paths.PACKAGE / n).read_bytes()).hexdigest() for n in names}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("clinc", "cifar100"), required=True)
    parser.add_argument("--workers", type=int, default=20)
    a = parser.parse_args()
    out = OUTPUT / a.dataset
    if out.exists():
        raise FileExistsError(out)
    began = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run_task, tasks(a.dataset)))
    out.mkdir(parents=True)
    for r in results:
        base._write(out / f"partB-{r['spec']['name']}.json.gz", r)
    meta = {"study": "preregistered prospective confirmation", "dataset": a.dataset,
            "wall_seconds": time.monotonic() - began, "python": platform.python_version(),
            "source_sha256": sources(), "raw_sha256": {p.name: base._sha256(p) for p in sorted(out.glob("*.json.gz"))}}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"tasks": len(results), "seconds": meta["wall_seconds"]}))


if __name__ == "__main__":
    main()
