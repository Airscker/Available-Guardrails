import importlib
import importlib.util
import json

import pytest




def load_module():
    return importlib.import_module("bandit_tool.tracegen.provenance")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_rejects_in_place_transformation(tmp_path):
    module = load_module()
    source = tmp_path / "trace.jsonl"
    write_jsonl(source, [{"id": 1}])

    with pytest.raises(ValueError, match="must differ"):
        module.validate_transform_paths(source, [source], force=False)


def test_existing_output_requires_force(tmp_path):
    module = load_module()
    source = tmp_path / "raw.jsonl"
    output = tmp_path / "fixed.jsonl"
    write_jsonl(source, [{"id": 1}])
    write_jsonl(output, [{"id": 2}])

    with pytest.raises(FileExistsError, match="--force"):
        module.validate_transform_paths(source, [output], force=False)

    module.validate_transform_paths(source, [output], force=True)


def test_file_metadata_records_hash_size_and_rows(tmp_path):
    module = load_module()
    trace = tmp_path / "trace.jsonl"
    write_jsonl(trace, [{"id": 1}, {"id": 2}])

    first = module.file_metadata(trace)
    second = module.file_metadata(trace)

    assert first == second
    assert first["sha256"] == second["sha256"]
    assert first["bytes"] == trace.stat().st_size
    assert first["records"] == 2


def test_manifest_preserves_source_and_output_lineage(tmp_path):
    module = load_module()
    source = tmp_path / "raw.jsonl"
    output = tmp_path / "fixed.jsonl"
    disagreements = tmp_path / "disagreements.jsonl"
    manifest_path = tmp_path / "manifest.json"
    rows = [{"id": 1, "true": "x"}]
    write_jsonl(source, rows)
    write_jsonl(output, rows)
    write_jsonl(disagreements, [])

    manifest = module.build_manifest(
        source=source,
        outputs={"transformed": output, "disagreements": disagreements},
        checker={"module": "bfcl.ast_checker", "version": "1.0", "commit": "abc"},
        command=["python", "bfcl_ast.py", str(source)],
        transformation={"model": "example", "categories": ["simple"]},
        created_at="2026-07-16T00:00:00Z",
    )
    module.write_manifest(manifest_path, manifest)
    loaded = json.loads(manifest_path.read_text())

    assert loaded["source"]["sha256"] == module.file_metadata(source)["sha256"]
    assert loaded["outputs"]["transformed"]["sha256"] == module.file_metadata(output)["sha256"]
    assert loaded["checker"]["commit"] == "abc"
    assert loaded["command"][1] == "bfcl_ast.py"


def test_default_paths_are_new_artifacts(tmp_path):
    module = load_module()
    source = tmp_path / "traces_bfcl.jsonl"
    project_root = tmp_path / "project"

    paths = module.default_transform_paths(source, project_root)

    assert paths["transformed"].name == "traces_bfcl_ast.jsonl"
    assert paths["by_category"].name == "traces_bfcl_ast_bycat.jsonl"
    assert paths["disagreements"].name == "traces_bfcl_ast_disagreements.jsonl"
    assert paths["manifest"].parent == project_root / "results" / "provenance" / "bfcl"
    assert source.resolve() not in {path.resolve() for path in paths.values()}


def test_end_to_end_transform_is_deterministic_and_preserves_source(tmp_path):
    module = load_module()
    rows = [
        {"text": "a", "pred": "tool", "args": {"x": 1}, "true": "old"},
        {"text": "b", "pred": "tool", "args": {"x": 2}, "true": "old"},
    ]
    original = json.loads(json.dumps(rows))

    def evaluate(row):
        if row["text"] == "a":
            return "simple", True, False
        return "multiple", False, False

    first = module.transform_trace_rows(rows, evaluate)
    second = module.transform_trace_rows(rows, evaluate)
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    disagreement_path = tmp_path / "disagreements.jsonl"
    module.write_jsonl(first_path, first["transformed"])
    module.write_jsonl(second_path, second["transformed"])
    module.write_jsonl(disagreement_path, first["disagreements"])

    assert rows == original
    assert first == second
    assert module.file_metadata(first_path)["sha256"] == module.file_metadata(
        second_path
    )["sha256"]
    assert first["transformed"][0]["true"] == "tool"
    assert first["transformed"][1]["true"] == "__wrong__"
    assert len(first["disagreements"]) == 1
    assert json.loads(disagreement_path.read_text())["id"] == "a"
