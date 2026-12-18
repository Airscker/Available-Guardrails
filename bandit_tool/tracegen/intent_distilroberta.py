"""Frozen second-architecture outer traces using DistilRoBERTa.

This module reuses the audited data, training, inference, and manifest logic in
``intent_deberta.py`` while replacing only the preregistered architecture
identity, revision, batch size, output root, and artifact stem.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from bandit_tool.tracegen import intent_deberta as base
from bandit_tool import paths


MODEL_ID = "distilbert/distilroberta-base"
MODEL_REVISION = "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
DEFAULT_OUTPUT_ROOT = paths.MODELS / "distilroberta"
BATCH_SIZE = 128


_original_base_manifest = base.base_manifest


def output_paths(output_root: Path, dataset: str, seed: int, stage: str):
    if stage == "auxiliary":
        stem = f"distilroberta-{dataset}.auxiliary-seed-{seed}"
        return (
            output_root / "auxiliary" / f"{stem}.npz",
            output_root / "manifests" / f"{stem}.manifest.json",
        )
    stem = f"distilroberta-{dataset}.model-seed-{seed}"
    return (
        output_root / "traces" / f"{stem}.jsonl",
        output_root / "manifests" / f"{stem}.manifest.json",
    )


def architecture_manifest(*args, **kwargs):
    payload = _original_base_manifest(*args, **kwargs)
    payload["experiment"] = "iclr2027_independent_distilroberta_replication"
    payload["architecture_stratum"] = "distilroberta"
    return payload


def _configure_base():
    base.MODEL_ID = MODEL_ID
    base.MODEL_REVISION = MODEL_REVISION
    base.DEFAULT_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT
    base.BATCH_SIZE = BATCH_SIZE
    base.output_paths = output_paths
    base.base_manifest = architecture_manifest


def main():
    _configure_base()
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("auxiliary", "primary"), required=True)
    parser.add_argument("--dataset", choices=base.DATASETS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    output_root = base.validate_output_root(arguments.output_root)
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(arguments.device)
    if arguments.stage == "auxiliary":
        base.run_auxiliary(
            arguments.dataset, arguments.seed, output_root, device, arguments.force
        )
    else:
        base.run_primary(
            arguments.dataset, arguments.seed, output_root, device, arguments.force
        )


if __name__ == "__main__":
    main()
