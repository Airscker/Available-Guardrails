import importlib
"""Contract tests for allocation-efficient certification."""

import importlib.util
import gzip
import json

import numpy as np


def load_module():
    return importlib.import_module("bandit_tool.core.label_allocation")


def _row(index, split):
    correct = index % 5 != 0
    true = "a" if index % 2 else "b"
    pred = true if correct else ("b" if true == "a" else "a")
    confidence = 0.95 if correct else 0.2
    return {
        "split": split, "text": f"{split}-{index}", "true": true, "pred": pred,
        "conf": confidence, "margin": confidence, "entropy": 1 - confidence,
        "mc_disagree": float(not correct), "m2_agree": float(correct),
        "m2_conf": confidence,
    }


def _dataset(module, tmp_path):
    path = tmp_path / "toy.jsonl"
    rows = [_row(i, "eval") for i in range(100)]
    rows += [_row(i, "test") for i in range(40)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return module.load_trace_dataset(path, name="toy")


def test_two_way_reuses_development_but_keeps_certification_disjoint(tmp_path):
    module = load_module()
    dataset = _dataset(module, tmp_path)
    shuffled = np.random.default_rng(3).permutation(np.flatnonzero(dataset.split == "eval"))
    development, certification = shuffled[:40], shuffled[40:]
    test = np.flatnonzero(dataset.split == "test")
    result = module._run_split_policy(
        dataset, development, development, certification, test,
        "qhat", "global", 0.8, 0.1, "two_way_dev_40",
    )
    assert result["role_sha256"]["planning"] == result["role_sha256"]["score_fit"]
    assert result["role_sha256"]["certification"] != result["role_sha256"]["planning"]
    assert result["role_counts"] == {
        "planning": 40, "score_fit": 40, "certification": 60, "test": 40
    }


def test_crossfit_spends_delta_across_folds_and_classes(tmp_path):
    module = load_module()
    dataset = _dataset(module, tmp_path)
    evaluation = np.flatnonzero(dataset.split == "eval")
    test = np.flatnonzero(dataset.split == "test")
    result = module._run_crossfit_policy(
        dataset, evaluation, test, seed=4, folds=2, score_name="raw_confidence",
        population="per_class_simultaneous", tau=0.8, delta=0.1,
    )
    assert result["total_policy_units"] == 4
    assert all(
        certificate["calibration_delta"] == 0.025
        for fold in result["folds"]
        for certificate in fold["unit_certificates"].values()
    )
    assert sum(fold["certification_count"] for fold in result["folds"]) == 100


def test_compressed_json_writer_is_deterministic(tmp_path):
    module = load_module()
    left, right = tmp_path / "left.json.gz", tmp_path / "right.json.gz"
    module._write_json_gzip(left, {"b": [2, 1], "a": 3})
    module._write_json_gzip(right, {"a": 3, "b": [2, 1]})
    assert left.read_bytes() == right.read_bytes()
    with gzip.open(left, "rt") as handle:
        assert json.load(handle) == {"a": 3, "b": [2, 1]}
