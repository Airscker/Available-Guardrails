"""Immutable trace-transformation provenance helpers."""

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple


def default_transform_paths(
    source: Path,
    project_root: Path,
) -> Dict[str, Path]:
    """Return non-mutating default destinations for one source trace."""
    source = Path(source)
    transformed = source.with_name(f"{source.stem}_ast.jsonl")
    return {
        "transformed": transformed,
        "by_category": transformed.with_name(f"{transformed.stem}_bycat.jsonl"),
        "disagreements": transformed.with_name(
            f"{transformed.stem}_disagreements.jsonl"
        ),
        "manifest": Path(project_root)
        / "results"
        / "provenance"
        / "bfcl"
        / f"{source.stem}_to_{transformed.stem}.manifest.json",
    }


def transform_trace_rows(
    rows: Sequence[Mapping[str, Any]],
    evaluate: Callable[[Mapping[str, Any]], Tuple[str, bool, bool]],
) -> Dict[str, Any]:
    """Transform trace rows from evaluator outcomes without mutating inputs."""
    transformed = []
    by_category = []
    disagreements = []
    accuracy = defaultdict(list)

    for row in rows:
        category, official_ok, matcher_ok = evaluate(row)
        official_ok = bool(official_ok)
        matcher_ok = bool(matcher_ok)
        accuracy[category].append(official_ok)
        if official_ok != matcher_ok:
            disagreements.append(
                {
                    "id": row["text"],
                    "category": category,
                    "pred": row["pred"],
                    "args": row["args"],
                    "official_ast_correct": official_ok,
                    "builtin_matcher_correct": matcher_ok,
                    "disagreement_type": "matcher_vs_official_ast",
                }
            )

        fixed = dict(row)
        fixed["true"] = row["pred"] if official_ok else "__wrong__"
        transformed.append(fixed)

        grouped = dict(fixed)
        grouped["pred"] = category
        grouped["true"] = category if official_ok else "__oos__"
        by_category.append(grouped)

    return {
        "transformed": transformed,
        "by_category": by_category,
        "disagreements": disagreements,
        "accuracy": dict(accuracy),
    }


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write deterministic JSONL content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")


def file_metadata(path: Path) -> Dict[str, Any]:
    """Return stable content metadata for a JSONL artifact."""
    path = Path(path)
    digest = hashlib.sha256()
    size = 0
    records = 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            size += len(line)
            if line.strip():
                records += 1
    return {
        "path": str(path.resolve()),
        "sha256": digest.hexdigest(),
        "bytes": size,
        "records": records,
    }


def validate_transform_paths(
    source: Path,
    outputs: Iterable[Path],
    force: bool,
) -> None:
    """Reject in-place, colliding, or accidental overwrite destinations."""
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)

    source_resolved = source.resolve()
    output_paths = [Path(path) for path in outputs]
    output_resolved = [path.resolve() for path in output_paths]
    if source_resolved in output_resolved:
        raise ValueError("source and output paths must differ")
    if len(set(output_resolved)) != len(output_resolved):
        raise ValueError("all output paths must differ")

    existing = [path for path in output_paths if path.exists()]
    if existing and not force:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"outputs already exist; use --force: {names}")


def build_manifest(
    source: Path,
    outputs: Mapping[str, Path],
    checker: Mapping[str, str],
    command: Sequence[str],
    transformation: Mapping[str, Any],
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a complete source-to-output lineage manifest."""
    timestamp = created_at or datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )
    return {
        "schema_version": 1,
        "created_at": timestamp,
        "source": file_metadata(Path(source)),
        "outputs": {
            name: file_metadata(Path(path)) for name, path in outputs.items()
        },
        "checker": dict(checker),
        "command": list(command),
        "transformation": dict(transformation),
    }


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write a deterministic manifest without mutating referenced artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
