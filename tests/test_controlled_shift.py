import numpy as np
import pytest


from bandit_tool.intent import controlled_shift as module
from bandit_tool.core.traces import TraceDataset


def toy_dataset():
    size = 24
    labels = np.asarray([0] * 8 + [1] * 8 + [-1] * 8)
    predictions = np.asarray([0] * 7 + [1] + [1] * 7 + [0] + [0] * 8)
    features = np.zeros((size, 6))
    features[:, 0] = np.tile(np.linspace(0.1, 0.9, 8), 3)
    features[:, 1:] = np.arange(size)[:, None] / size
    return TraceDataset(
        name="toy", source_sha256="0" * 64, labels=labels,
        predictions=predictions, features=features,
        split=np.asarray(["test"] * size),
        record_ids=tuple(f"record-{i}" for i in range(size)),
        feature_names=tuple(f"f{i}" for i in range(6)),
    )


def test_deployment_pools_are_disjoint_complete_and_deterministic():
    dataset = toy_dataset()
    first = module.deployment_pools(dataset)
    second = module.deployment_pools(dataset)
    for group in ("in_scope", "oos"):
        calibration = set(first["calibration"][group])
        evaluation = set(first["evaluation"][group])
        assert calibration.isdisjoint(evaluation)
        expected = set(np.flatnonzero(
            (dataset.labels == -1) if group == "oos" else (dataset.labels != -1)
        ))
        assert calibration | evaluation == expected
        assert first["calibration"][group].tolist() == second["calibration"][group].tolist()


def test_mixture_draw_is_deterministic_and_has_expected_prevalence():
    pools = {"in_scope": np.arange(10), "oos": np.arange(10, 20)}
    first = module.draw_mixture(pools, 0.30, 100_000, 17)
    second = module.draw_mixture(pools, 0.30, 100_000, 17)
    assert np.array_equal(first, second)
    assert (first >= 10).mean() == pytest.approx(0.30, abs=0.005)


def test_conditional_shift_is_feature_preserving_stable_and_nested():
    dataset = toy_dataset()
    original_features = dataset.features.copy()
    base = module.conditional_correctness(dataset, 0.0)
    mild = module.conditional_correctness(dataset, 0.10)
    severe = module.conditional_correctness(dataset, 0.20)
    assert np.array_equal(dataset.features, original_features)
    assert np.all(severe <= mild)
    assert np.all(mild <= base)
    assert np.array_equal(mild, module.conditional_correctness(dataset, 0.10))


def test_oracle_label_prior_weights_and_rejection_recover_target_mixture():
    dataset = toy_dataset()
    source = module.draw_mixture(
        {"in_scope": np.arange(16), "oos": np.arange(16, 24)},
        module.SOURCE_OOS_PREVALENCE, 500_000, 7,
    )
    weights = module.oracle_weights(dataset, source, "label_prior", 0.30)
    accepted = module.rejection_sample(source, weights, 11)
    assert (dataset.labels[accepted] == -1).mean() == pytest.approx(0.30, abs=0.01)


def test_exact_mixture_evaluation():
    dataset = toy_dataset()
    pools = {
        "in_scope": np.asarray([0, 1, 8, 9]),
        "oos": np.asarray([16, 17, 18, 19]),
    }
    score = np.asarray([0.9 if i % 2 == 0 else 0.1 for i in range(24)])
    correct = dataset.labels == dataset.predictions
    result = module.evaluate_threshold(dataset, pools, score, correct, 0.5, 0.25)
    assert result["coverage"] == pytest.approx(0.5)
    expected_correct_mass = 0.75 * 0.5 + 0.25 * 0.0
    assert result["realized_precision"] == pytest.approx(expected_correct_mass / 0.5)


def test_scenario_grid_is_frozen_and_unique():
    specs = module.scenario_specs()
    assert len(specs) == 11
    assert len({spec["name"] for spec in specs}) == 11
    assert [spec["oos_prevalence"] for spec in specs if spec["shift_type"] == "label_prior"] == list(module.LABEL_PRIOR_LEVELS)


def test_output_root_guard(tmp_path):
    with pytest.raises(ValueError, match="root must be within"):
        module.validate_root(tmp_path)
