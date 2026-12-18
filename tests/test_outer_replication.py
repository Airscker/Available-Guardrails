import numpy as np
import pytest


from bandit_tool.intent import outer_replication as outer


def test_hierarchical_summary_is_deterministic_and_model_weighted():
    arrays = [[0.0, 0.0], [1.0] * 20]
    first = outer.hierarchical_summary(arrays, seed=7, replicates=1_000)
    second = outer.hierarchical_summary(arrays, seed=7, replicates=1_000)
    assert first == second
    assert first["mean_of_model_means"] == pytest.approx(0.5)
    assert first["independent_model_count"] == 2
    assert first["resplit_counts_by_model"] == [2, 20]


def test_hierarchical_summary_constant_interval():
    summary = outer.hierarchical_summary(
        [[0.25] * 3, [0.25] * 5], seed=9, replicates=100
    )
    assert summary["hierarchical_bootstrap_95_interval"] == [0.25, 0.25]
    assert summary["between_model_sd"] == 0.0


def test_hierarchical_summary_handles_unequal_nonempty_resplits():
    summary = outer.hierarchical_summary(
        [[0.0], [0.0, 1.0, 1.0]], seed=11, replicates=500
    )
    assert summary["mean_of_model_means"] == pytest.approx(1.0 / 3.0)
    low, high = summary["hierarchical_bootstrap_95_interval"]
    assert 0.0 <= low <= high <= 1.0


def test_paired_arrays_preserve_model_nesting():
    rows = [
        {"resplits": [
            {"global": {"a": {"coverage": 0.4}, "b": {"coverage": 0.1}}},
            {"global": {"a": {"coverage": 0.2}, "b": {"coverage": 0.3}}},
        ]}
    ]
    arrays = outer.paired_arrays(rows, "global", "a", "b", "coverage")
    assert np.allclose(arrays, [[0.3, -0.1]])


def test_root_and_design_guards(tmp_path):
    with pytest.raises(ValueError, match="within"):
        outer.validate_root(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        outer.run_model(outer.DEFAULT_ROOT, "clinc", 8)
