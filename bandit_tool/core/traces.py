"""Immutable adapter for shared eval/test prediction traces."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np


FEATURE_NAMES = (
    "conf",
    "margin",
    "entropy",
    "mc_disagree",
    "m2_agree",
    "m2_conf",
)
_CORE_FIELDS = {"split", "true", "pred"}
_METADATA_FIELDS = {"text", "args", "category"}
_ALLOWED_FIELDS = _CORE_FIELDS | set(FEATURE_NAMES) | _METADATA_FIELDS
_INCORRECT_LABELS = {"__oos__", "__wrong__"}


@dataclass(frozen=True)
class TraceDataset:
    name: str
    source_sha256: str
    labels: np.ndarray
    predictions: np.ndarray
    features: np.ndarray
    split: np.ndarray
    record_ids: tuple[str, ...]
    feature_names: tuple[str, ...]


def _immutable_array(values, *, dtype=None) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    immutable = np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(
        array.shape
    )
    return immutable


def _canonical_record_id(row) -> str:
    encoded = json.dumps(
        row,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_rows(path: Path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}: invalid JSON on line {line_number}: {error.msg}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(
                    f"{path}: line {line_number} must contain a JSON object"
                )
            rows.append((line_number, row))
    if not rows:
        raise ValueError(f"{path}: trace contains no records")
    return rows


def load_trace_dataset(path: Path, *, name: str) -> TraceDataset:
    """Load one trace without modifying it and normalize labels deterministically."""
    path = Path(path)
    source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    numbered_rows = _read_rows(path)

    for line_number, row in numbered_rows:
        missing_core = sorted(_CORE_FIELDS - row.keys())
        if missing_core:
            raise ValueError(
                f"{path}: line {line_number} missing required fields: "
                + ", ".join(missing_core)
            )
        missing_features = sorted(set(FEATURE_NAMES) - row.keys())
        if missing_features:
            raise ValueError(
                f"{path}: line {line_number} missing feature fields: "
                + ", ".join(missing_features)
            )
        unknown = sorted(row.keys() - _ALLOWED_FIELDS)
        if unknown:
            raise ValueError(
                f"{path}: line {line_number} unknown fields: "
                + ", ".join(unknown)
            )
        if row["split"] not in {"eval", "test"}:
            raise ValueError(
                f"{path}: line {line_number} split must be 'eval' or 'test'"
            )
        if not isinstance(row["true"], str) or not isinstance(row["pred"], str):
            raise ValueError(
                f"{path}: line {line_number} true and pred must be strings"
            )

    rows = [row for _, row in numbered_rows]
    class_names = sorted(
        {
            label
            for row in rows
            for label in (row["true"], row["pred"])
            if label not in _INCORRECT_LABELS
        }
    )
    class_index = {label: index for index, label in enumerate(class_names)}

    labels = [
        -1 if row["true"] in _INCORRECT_LABELS else class_index[row["true"]]
        for row in rows
    ]
    predictions = [
        -1 if row["pred"] in _INCORRECT_LABELS else class_index[row["pred"]]
        for row in rows
    ]
    try:
        features = np.asarray(
            [[row[feature] for feature in FEATURE_NAMES] for row in rows],
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: feature values must be numeric") from error

    return TraceDataset(
        name=name,
        source_sha256=source_sha256,
        labels=_immutable_array(labels, dtype=np.int64),
        predictions=_immutable_array(predictions, dtype=np.int64),
        features=_immutable_array(features, dtype=float),
        split=_immutable_array([row["split"] for row in rows]),
        record_ids=tuple(_canonical_record_id(row) for row in rows),
        feature_names=FEATURE_NAMES,
    )


def split_eval_roles(dataset: TraceDataset, seed: int) -> Dict[str, np.ndarray]:
    """Deterministically partition eval rows while retaining all test rows."""
    eval_indices = np.flatnonzero(dataset.split == "eval")
    shuffled = np.random.default_rng(seed).permutation(eval_indices)
    planning_end = int(0.4 * len(shuffled))
    score_fit_end = int(0.76 * len(shuffled))

    roles = {
        "planning_A": shuffled[:planning_end],
        "score_fit_B1": shuffled[planning_end:score_fit_end],
        "certification_B2": shuffled[score_fit_end:],
        "test": np.flatnonzero(dataset.split == "test"),
    }
    return {
        role: _immutable_array(indices, dtype=np.int64)
        for role, indices in roles.items()
    }
