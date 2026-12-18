"""Train independently seeded DeBERTa models and emit immutable traces.

The auxiliary stage trains one fixed model per dataset and stores probabilities
used only for the cross-model trace features.  The primary stage trains one
independent model seed and emits the eval/test JSONL consumed by the CPU
certification pipeline.  Model seeds, rather than downstream calibration
resplits, are the independent experimental units.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
DATA_DIR = paths.DATA
DEFAULT_OUTPUT_ROOT = paths.MODELS / "deberta"
MODEL_ID = "microsoft/deberta-v3-base"
MODEL_REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
EPOCHS = 4
BATCH_SIZE = 64
INFERENCE_BATCH_SIZE = 256
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.06
MAX_LENGTH = 64
MC_PASSES = 8
AUXILIARY_SEED = 100
DATASETS = ("clinc", "banking", "hwu")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_clinc(data_dir: Path):
    path = data_dir / "clinc150.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    def split(name):
        return [text for text, _ in data[name]], [label for _, label in data[name]]

    x_train, y_train = split("train")
    x_eval, y_eval = split("val")
    x_test, y_test = split("test")
    oos_eval = [text for text, _ in data["oos_val"]]
    oos_eval += [text for text, _ in data["oos_train"]]
    oos_test = [text for text, _ in data["oos_test"]]
    return x_train, y_train, x_eval, y_eval, x_test, y_test, oos_eval, oos_test


def load_banking(data_dir: Path):
    def read_csv(path):
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        return [row["text"] for row in rows], [row["category"] for row in rows]

    x_all, y_all = read_csv(data_dir / "banking_train.csv")
    x_test, y_test = read_csv(data_dir / "banking_test.csv")
    rng = np.random.default_rng(0)
    by_class = collections.defaultdict(list)
    for index, label in enumerate(y_all):
        by_class[label].append(index)
    eval_indices = set()
    for indices in by_class.values():
        shuffled = rng.permutation(indices)
        eval_indices.update(shuffled[: max(8, len(indices) // 4)].tolist())
    ordered_eval = sorted(eval_indices)
    ordered_train = [index for index in range(len(x_all)) if index not in eval_indices]
    return (
        [x_all[index] for index in ordered_train],
        [y_all[index] for index in ordered_train],
        [x_all[index] for index in ordered_eval],
        [y_all[index] for index in ordered_eval],
        x_test,
        y_test,
        [],
        [],
    )


def load_hwu(data_dir: Path):
    with (data_dir / "hwu_raw.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=";"))
    usable = [
        (row["answer"].strip(), f'{row["scenario"]}_{row["intent"]}')
        for row in rows
        if row["status"]
        and "IRR" not in row["status"].upper()
        and row["answer"]
        and row["answer"].strip()
        and row["scenario"]
        and row["intent"]
    ]
    by_class = collections.defaultdict(list)
    for text, label in usable:
        by_class[label].append(text)
    rng = np.random.default_rng(0)
    x_train, y_train, x_eval, y_eval, x_test, y_test = [], [], [], [], [], []
    for label, texts in by_class.items():
        shuffled = list(rng.permutation(texts))
        count = len(shuffled)
        n_test, n_eval = max(1, int(0.2 * count)), max(1, int(0.25 * count))
        x_test.extend(shuffled[:n_test])
        y_test.extend([label] * n_test)
        x_eval.extend(shuffled[n_test : n_test + n_eval])
        y_eval.extend([label] * n_eval)
        x_train.extend(shuffled[n_test + n_eval :])
        y_train.extend([label] * (count - n_test - n_eval))
    return x_train, y_train, x_eval, y_eval, x_test, y_test, [], []


LOADERS = {"clinc": load_clinc, "banking": load_banking, "hwu": load_hwu}
SOURCE_FILES = {
    "clinc": ("clinc150.json",),
    "banking": ("banking_train.csv", "banking_test.csv"),
    "hwu": ("hwu_raw.csv",),
}


def prepare_dataset(dataset: str, data_dir: Path = DATA_DIR):
    values = LOADERS[dataset](Path(data_dir))
    x_train, y_train, x_eval, y_eval, x_test, y_test, oos_eval, oos_test = values
    classes = tuple(sorted(set(y_train)))
    class_index = {label: index for index, label in enumerate(classes)}
    if set(y_eval + y_test) - set(classes):
        raise ValueError("eval/test contains an in-scope label absent from training")
    eval_texts = tuple(x_eval + oos_eval)
    eval_labels = tuple(y_eval + ["__oos__"] * len(oos_eval))
    test_texts = tuple(x_test + oos_test)
    test_labels = tuple(y_test + ["__oos__"] * len(oos_test))
    records = [
        {"split": split, "text": text, "true": label}
        for split, texts, labels in (
            ("train", x_train, y_train),
            ("eval", eval_texts, eval_labels),
            ("test", test_texts, test_labels),
        )
        for text, label in zip(texts, labels)
    ]
    return {
        "train_texts": tuple(x_train),
        "train_label_indices": np.asarray(
            [class_index[label] for label in y_train], dtype=np.int64
        ),
        "eval_texts": eval_texts,
        "eval_labels": eval_labels,
        "test_texts": test_texts,
        "test_labels": test_labels,
        "classes": classes,
        "fingerprint": canonical_sha256(records),
        "counts": {
            "train": len(x_train),
            "eval": len(eval_texts),
            "test": len(test_texts),
            "classes": len(classes),
            "eval_oos": len(oos_eval),
            "test_oos": len(oos_test),
        },
        "source_files": {
            name: sha256_file(Path(data_dir) / name) for name in SOURCE_FILES[dataset]
        },
    }


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_model(data, seed: int, device: torch.device):
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        num_labels=len(data["classes"]),
        dtype=torch.float32,
    ).to(device)
    if next(model.parameters()).dtype != torch.float32:
        raise RuntimeError("the frozen training contract requires float32 parameters")
    encoded = tokenizer(
        list(data["train_texts"]),
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    tensors = [encoded["input_ids"], encoded["attention_mask"]]
    tensors.append(torch.as_tensor(data["train_label_indices"], dtype=torch.long))
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    total_steps = EPOCHS * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(WARMUP_FRACTION * total_steps),
        total_steps,
    )
    history = []
    for epoch in range(EPOCHS):
        model.train()
        loss_sum = 0.0
        examples = 0
        for input_ids, attention_mask, labels in loader:
            batch_count = len(labels)
            output = model(
                input_ids=input_ids.to(device, non_blocking=True),
                attention_mask=attention_mask.to(device, non_blocking=True),
                labels=labels.to(device, non_blocking=True),
            )
            if not torch.isfinite(output.loss):
                raise FloatingPointError(
                    f"non-finite training loss at epoch {epoch + 1}"
                )
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += float(output.loss.detach()) * batch_count
            examples += batch_count
        mean_loss = loss_sum / examples
        history.append(mean_loss)
        print(
            f"dataset training seed={seed} epoch={epoch + 1}/{EPOCHS} "
            f"mean_loss={mean_loss:.6f}",
            flush=True,
        )
    return tokenizer, model, history


@torch.inference_mode()
def softmax_probabilities(tokenizer, model, texts, device, *, dropout_seed=None):
    if dropout_seed is None:
        model.eval()
    else:
        torch.manual_seed(dropout_seed)
        torch.cuda.manual_seed_all(dropout_seed)
        model.train()
    pieces = []
    for start in range(0, len(texts), INFERENCE_BATCH_SIZE):
        encoded = tokenizer(
            list(texts[start : start + INFERENCE_BATCH_SIZE]),
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        ).to(device)
        logits = model(**encoded).logits
        pieces.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(pieces, axis=0)


def validate_output_root(output_root: Path) -> Path:
    output_root = Path(output_root).resolve()
    expected = DEFAULT_OUTPUT_ROOT.resolve()
    if output_root != expected and expected not in output_root.parents:
        raise ValueError(f"output root must be within {expected}")
    return output_root


def output_paths(output_root: Path, dataset: str, seed: int, stage: str):
    if stage == "auxiliary":
        stem = f"deberta-{dataset}.auxiliary-seed-{seed}"
        return (
            output_root / "auxiliary" / f"{stem}.npz",
            output_root / "manifests" / f"{stem}.manifest.json",
        )
    stem = f"deberta-{dataset}.model-seed-{seed}"
    return (
        output_root / "traces" / f"{stem}.jsonl",
        output_root / "manifests" / f"{stem}.manifest.json",
    )


def ensure_new_outputs(paths, force=False):
    existing = [path for path in paths if path.exists()]
    if existing and not force:
        raise FileExistsError("outputs exist: " + ", ".join(map(str, existing)))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def package_versions():
    names = ("accelerate", "numpy", "sentencepiece", "torch", "transformers")
    return {name: importlib.metadata.version(name) for name in names}


def git_state():
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def base_manifest(dataset, seed, stage, data, device, runtime_seconds, history):
    return {
        "schema_version": 1,
        "experiment": "iclr2027_independent_deberta_outer_replication",
        "stage": stage,
        "dataset": dataset,
        "seed": int(seed),
        "independent_unit": stage == "primary",
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "training": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_fraction": WARMUP_FRACTION,
            "max_length": MAX_LENGTH,
            "parameter_dtype": "float32",
            "epoch_mean_loss": history,
        },
        "data": {
            "fingerprint": data["fingerprint"],
            "counts": data["counts"],
            "source_sha256": data["source_files"],
            "split_seed": 0,
        },
        "environment": {
            "python": platform.python_version(),
            "packages": package_versions(),
            "torch_cuda": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "runtime_seconds": runtime_seconds,
        "git": git_state(),
        "command": sys.argv,
    }


def run_auxiliary(dataset, seed, output_root, device, force=False):
    if seed != AUXILIARY_SEED:
        raise ValueError(f"the frozen auxiliary seed is {AUXILIARY_SEED}")
    artifact_path, manifest_path = output_paths(output_root, dataset, seed, "auxiliary")
    ensure_new_outputs((artifact_path, manifest_path), force)
    data = prepare_dataset(dataset)
    start = time.perf_counter()
    tokenizer, model, history = train_model(data, seed, device)
    texts = data["eval_texts"] + data["test_texts"]
    probabilities = softmax_probabilities(tokenizer, model, texts, device)
    np.savez_compressed(
        artifact_path,
        probabilities=probabilities.astype(np.float32),
        classes=np.asarray(data["classes"]),
        data_fingerprint=np.asarray(data["fingerprint"]),
        eval_count=np.asarray(len(data["eval_texts"]), dtype=np.int64),
        test_count=np.asarray(len(data["test_texts"]), dtype=np.int64),
    )
    manifest = base_manifest(
        dataset, seed, "auxiliary", data, device, time.perf_counter() - start, history
    )
    manifest["artifact"] = {
        "path": str(artifact_path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(artifact_path),
        "bytes": artifact_path.stat().st_size,
        "probability_shape": list(probabilities.shape),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {artifact_path}", flush=True)
    print(f"wrote {manifest_path}", flush=True)


def load_auxiliary(output_root, dataset, data):
    artifact_path, manifest_path = output_paths(
        output_root, dataset, AUXILIARY_SEED, "auxiliary"
    )
    if not artifact_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"missing frozen auxiliary artifact for {dataset}")
    with np.load(artifact_path, allow_pickle=False) as archive:
        probabilities = archive["probabilities"].astype(float)
        classes = tuple(str(value) for value in archive["classes"].tolist())
        fingerprint = str(archive["data_fingerprint"].item())
        eval_count = int(archive["eval_count"].item())
        test_count = int(archive["test_count"].item())
    expected_shape = (
        len(data["eval_texts"]) + len(data["test_texts"]),
        len(data["classes"]),
    )
    if probabilities.shape != expected_shape:
        raise ValueError("auxiliary probability shape mismatch")
    if classes != data["classes"] or fingerprint != data["fingerprint"]:
        raise ValueError("auxiliary data/class identity mismatch")
    if (eval_count, test_count) != (
        len(data["eval_texts"]),
        len(data["test_texts"]),
    ):
        raise ValueError("auxiliary split-count mismatch")
    if sha256_file(artifact_path) != json.loads(manifest_path.read_text())["artifact"]["sha256"]:
        raise ValueError("auxiliary artifact hash mismatch")
    return probabilities, artifact_path


def trace_rows(texts, labels, split, classes, probabilities, mc_probabilities, auxiliary):
    top = np.argsort(-probabilities, axis=1)
    predictions = top[:, 0]
    rows = np.arange(len(texts))
    vote_share = (mc_probabilities.argmax(axis=-1) == predictions[None, :]).mean(0)
    for index, (text, label) in enumerate(zip(texts, labels)):
        prediction = int(predictions[index])
        yield {
            "split": split,
            "text": text,
            "true": label,
            "pred": classes[prediction],
            "conf": float(probabilities[index, prediction]),
            "margin": float(
                probabilities[index, prediction] - probabilities[index, top[index, 1]]
            ),
            "entropy": float(
                -(probabilities[index] * np.log(probabilities[index] + 1e-12)).sum()
                / np.log(len(classes))
            ),
            "mc_disagree": float(1.0 - vote_share[index]),
            "m2_agree": float(auxiliary[index].argmax() == prediction),
            "m2_conf": float(auxiliary[index, prediction]),
        }


def run_primary(dataset, seed, output_root, device, force=False):
    if seed not in range(5):
        raise ValueError("the frozen primary seeds are 0, 1, 2, 3, and 4")
    trace_path, manifest_path = output_paths(output_root, dataset, seed, "primary")
    ensure_new_outputs((trace_path, manifest_path), force)
    data = prepare_dataset(dataset)
    auxiliary, auxiliary_path = load_auxiliary(output_root, dataset, data)
    start = time.perf_counter()
    tokenizer, model, history = train_model(data, seed, device)
    texts = data["eval_texts"] + data["test_texts"]
    probabilities = softmax_probabilities(tokenizer, model, texts, device)
    mc_probabilities = np.stack(
        [
            softmax_probabilities(
                tokenizer,
                model,
                texts,
                device,
                dropout_seed=seed * 10_000 + pass_index,
            )
            for pass_index in range(MC_PASSES)
        ]
    )
    eval_count = len(data["eval_texts"])
    with trace_path.open("w", encoding="utf-8") as handle:
        for row in trace_rows(
            data["eval_texts"],
            data["eval_labels"],
            "eval",
            data["classes"],
            probabilities[:eval_count],
            mc_probabilities[:, :eval_count],
            auxiliary[:eval_count],
        ):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        for row in trace_rows(
            data["test_texts"],
            data["test_labels"],
            "test",
            data["classes"],
            probabilities[eval_count:],
            mc_probabilities[:, eval_count:],
            auxiliary[eval_count:],
        ):
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    predictions = probabilities[eval_count:].argmax(axis=1)
    in_scope = np.asarray([label != "__oos__" for label in data["test_labels"]])
    in_scope_correct = np.asarray(
        [
            data["classes"][prediction] == label
            for prediction, label in zip(predictions, data["test_labels"])
        ]
    )[in_scope]
    manifest = base_manifest(
        dataset, seed, "primary", data, device, time.perf_counter() - start, history
    )
    manifest.update(
        {
            "mc_passes": MC_PASSES,
            "mc_dropout_seeds": [seed * 10_000 + index for index in range(MC_PASSES)],
            "auxiliary": {
                "seed": AUXILIARY_SEED,
                "path": str(auxiliary_path.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(auxiliary_path),
            },
            "test_in_scope_accuracy": float(in_scope_correct.mean()),
            "artifact": {
                "path": str(trace_path.relative_to(PROJECT_ROOT)),
                "sha256": sha256_file(trace_path),
                "bytes": trace_path.stat().st_size,
                "records": len(texts),
            },
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"[{dataset} seed={seed}] in-scope test accuracy="
        f"{manifest['test_in_scope_accuracy']:.4f}",
        flush=True,
    )
    print(f"wrote {trace_path}", flush=True)
    print(f"wrote {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("auxiliary", "primary"), required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    output_root = validate_output_root(arguments.output_root)
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(arguments.device)
    if arguments.stage == "auxiliary":
        run_auxiliary(
            arguments.dataset, arguments.seed, output_root, device, arguments.force
        )
    else:
        run_primary(
            arguments.dataset, arguments.seed, output_root, device, arguments.force
        )


if __name__ == "__main__":
    main()
