import hashlib
import json

import numpy as np
import pytest

from bandit_tool.core.traces import load_trace_dataset, split_eval_roles


FEATURE_NAMES = (
    "conf",
    "margin",
    "entropy",
    "mc_disagree",
    "m2_agree",
    "m2_conf",
)


def trace_row(identifier, true, pred, split="eval", **overrides):
    row = {
        "split": split,
        "text": identifier,
        "true": true,
        "pred": pred,
        "conf": 0.8,
        "margin": 0.5,
        "entropy": 0.2,
        "mc_disagree": 0.0,
        "m2_agree": 1.0,
        "m2_conf": 0.7,
    }
    row.update(overrides)
    return row


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def role_record_ids(dataset, roles):
    return {
        role: tuple(dataset.record_ids[index] for index in indices)
        for role, indices in roles.items()
    }


def role_hashes(dataset, roles):
    return {
        role: hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest()
        for role, ids in role_record_ids(dataset, roles).items()
    }


def test_loads_class_name_labels_with_stable_provenance_and_read_only_arrays(
    tmp_path,
):
    trace = tmp_path / "deberta.jsonl"
    rows = [
        trace_row("eval-zebra", "zebra", "zebra", conf=0.9, margin=0.4),
        trace_row("eval-alpha", "alpha", "zebra", conf=0.9, margin=0.4),
        trace_row("eval-oos", "__oos__", "alpha"),
        trace_row("test-alpha", "alpha", "alpha", split="test"),
    ]
    write_jsonl(trace, rows)
    original = trace.read_bytes()

    first = load_trace_dataset(trace, name="deberta")
    second = load_trace_dataset(trace, name="deberta")

    assert first.source_sha256 == hashlib.sha256(original).hexdigest()
    assert first.source_sha256 == second.source_sha256
    assert first.record_ids == second.record_ids
    assert first.record_ids[0] == hashlib.sha256(
        json.dumps(
            rows[0], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()
    assert first.feature_names == FEATURE_NAMES
    assert first.labels.tolist() == [1, 0, -1, 0]
    assert first.predictions.tolist() == [1, 1, 0, 0]
    assert first.features.shape == (4, 6)
    assert first.features[0].tolist() == pytest.approx(
        [0.9, 0.4, 0.2, 0.0, 1.0, 0.7]
    )
    assert trace.read_bytes() == original
    for array in (
        first.labels,
        first.predictions,
        first.features,
        first.split,
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = array.flat[0]


def test_loads_bfcl_ast_category_oos_as_incorrect_not_a_class(tmp_path):
    trace = tmp_path / "bfcl_ast_bycat.jsonl"
    rows = [
        trace_row(
            "simple-0",
            "simple_python",
            "simple_python",
            category="simple_python",
            args={"x": 1},
        ),
        trace_row(
            "multiple-0",
            "__oos__",
            "multiple",
            category="multiple",
            args={"x": 2},
        ),
        trace_row(
            "live-0",
            "__wrong__",
            "live_simple",
            split="test",
            category="live_simple",
            args={},
        ),
    ]
    write_jsonl(trace, rows)

    dataset = load_trace_dataset(trace, name="bfcl")

    assert dataset.labels.tolist() == [2, -1, -1]
    assert dataset.predictions.tolist() == [2, 1, 0]
    assert max(dataset.predictions) == 2
    assert dataset.split.tolist() == ["eval", "eval", "test"]


def test_split_roles_are_disjoint_deterministic_and_leave_test_untouched(
    tmp_path,
):
    trace = tmp_path / "trace.jsonl"
    rows = [
        trace_row(f"eval-{index}", "alpha", "alpha") for index in range(10)
    ] + [
        trace_row("test-0", "alpha", "alpha", split="test"),
        trace_row("test-1", "alpha", "alpha", split="test"),
    ]
    write_jsonl(trace, rows)
    dataset = load_trace_dataset(trace, name="roles")

    first = split_eval_roles(dataset, seed=17)
    second = split_eval_roles(dataset, seed=17)

    assert tuple(first) == (
        "planning_A",
        "score_fit_B1",
        "certification_B2",
        "test",
    )
    eval_roles = [
        first["planning_A"],
        first["score_fit_B1"],
        first["certification_B2"],
    ]
    assert [len(indices) for indices in eval_roles] == [4, 3, 3]
    assert set(np.concatenate(eval_roles)) == set(range(10))
    assert sum(len(set(indices)) for indices in eval_roles) == 10
    assert first["test"].tolist() == [10, 11]
    assert role_hashes(dataset, first) == role_hashes(dataset, second)
    for indices in first.values():
        assert not indices.flags.writeable


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda row: row.pop("entropy"), "missing feature fields: entropy"),
        (
            lambda row: row.__setitem__("confidence_v2", 0.1),
            "unknown fields: confidence_v2",
        ),
    ],
)
def test_rejects_missing_or_unknown_feature_fields(tmp_path, change, message):
    trace = tmp_path / "invalid.jsonl"
    row = trace_row("eval-0", "alpha", "alpha")
    change(row)
    write_jsonl(trace, [row])

    with pytest.raises(ValueError, match=message):
        load_trace_dataset(trace, name="invalid")
