"""Recompute BFCL correctness without mutating the source trace.

The transformed trace, category view, disagreement log, and provenance
manifest are separate immutable artifacts. Existing destinations require
``--force``.
"""

import argparse
import inspect
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

from bandit_tool.tracegen.bfcl import is_correct
from bandit_tool.tracegen.provenance import (
    build_manifest,
    default_transform_paths,
    transform_trace_rows,
    validate_transform_paths,
    write_jsonl,
    write_manifest,
)
from bandit_tool import paths


DEFAULT_DATA = Path(
    os.environ.get("BFCL_DATA", "gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")
)
CATEGORIES = ["simple_python", "multiple", "live_simple", "live_multiple"]
MODEL = "gorilla-openfunctions-v2"  # underscore_to_dot=False (raw tool names)
PROJECT_ROOT = paths.ROOT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, help="immutable source JSONL")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--by-category-output", type=Path, default=None)
    parser.add_argument("--disagreements", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checker-commit", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def output_paths(args):
    paths = default_transform_paths(args.traces, PROJECT_ROOT)
    if args.output:
        paths["transformed"] = args.output
        if not args.by_category_output:
            paths["by_category"] = args.output.with_name(
                f"{args.output.stem}_bycat.jsonl"
            )
        if not args.disagreements:
            paths["disagreements"] = args.output.with_name(
                f"{args.output.stem}_disagreements.jsonl"
            )
    if args.by_category_output:
        paths["by_category"] = args.by_category_output
    if args.disagreements:
        paths["disagreements"] = args.disagreements
    if args.manifest:
        paths["manifest"] = args.manifest
    return paths


def repository_commit(path):
    try:
        return subprocess.run(
            ["git", "-C", str(Path(path).resolve().parent), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_version():
    for name in ("bfcl-eval", "bfcl_eval"):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return "unknown"


def load_references(data_dir):
    questions, answers = {}, {}
    for category in CATEGORIES:
        question_path = data_dir / f"BFCL_v4_{category}.json"
        answer_path = data_dir / "possible_answer" / f"BFCL_v4_{category}.json"
        for line in question_path.open():
            question = json.loads(line)
            questions[question["id"]] = (category, question)
        for line in answer_path.open():
            answer = json.loads(line)
            answers[answer["id"]] = answer
    return questions, answers


def main():
    args = parse_args()
    paths = output_paths(args)
    outputs = list(paths.values())
    validate_transform_paths(args.traces, outputs, force=args.force)
    checker_commit = args.checker_commit or repository_commit(
        Path(inspect.getfile(ast_checker))
    )
    if checker_commit == "unknown":
        raise RuntimeError(
            "could not determine the imported BFCL checker commit; "
            "pass --checker-commit"
        )
    checker = {
        "module": "bfcl_eval.eval_checker.ast_eval.ast_checker.ast_checker",
        "version": package_version(),
        "commit": checker_commit,
    }

    rows = [json.loads(line) for line in args.traces.open()]
    questions, answers = load_references(args.data_dir)

    def evaluate(row):
        item_id = row["text"]
        category, question = questions[item_id]
        answer = answers[item_id]
        try:
            result = ast_checker(
                question["function"],
                [{row["pred"]: row["args"]}],
                answer["ground_truth"],
                Language.PYTHON,
                category,
                MODEL,
            )
        except Exception as error:
            raise RuntimeError(
                f"official AST checker crashed for {item_id}: {error}"
            ) from error

        official_ok = bool(result["valid"])
        matcher_ok = bool(is_correct(row["pred"], row["args"], answer))
        return category, official_ok, matcher_ok

    transformed = transform_trace_rows(rows, evaluate)
    write_jsonl(paths["transformed"], transformed["transformed"])
    write_jsonl(paths["by_category"], transformed["by_category"])
    write_jsonl(paths["disagreements"], transformed["disagreements"])

    manifest = build_manifest(
        source=args.traces,
        outputs={
            "transformed": paths["transformed"],
            "by_category": paths["by_category"],
            "disagreements": paths["disagreements"],
        },
        checker=checker,
        command=[sys.executable, *sys.argv],
        transformation={
            "categories": CATEGORIES,
            "model": MODEL,
            "correctness_field": "true",
            "source_mutated": False,
            "data_commit": repository_commit(args.data_dir),
        },
    )
    write_manifest(paths["manifest"], manifest)

    accuracy = transformed["accuracy"]
    disagreements = transformed["disagreements"]
    total_correct = sum(sum(values) for values in accuracy.values())
    total = sum(len(values) for values in accuracy.values())
    agreement = total - len(disagreements)
    print(
        f"{paths['transformed']}: overall AST acc {total_correct / total:.4f} | "
        f"matcher agreement {agreement}/{total} = {agreement / total:.4f}"
    )
    for category, values in sorted(accuracy.items()):
        print(
            f"  {category:15s} {sum(values) / len(values):.4f} "
            f"(n={len(values)})"
        )
    print(f"manifest: {paths['manifest']}")


if __name__ == "__main__":
    main()
