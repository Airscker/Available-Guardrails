import hashlib
import importlib.util
import json

import pytest


np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")


REQUIRED_METRICS = {
    "F1",
    "R",
    "coverage",
    "global_precision",
    "requested_floor_failures",
    "dead_groups",
    "certified",
    "no_certificate",
    "contract",
    "comparison_metadata",
}


def load_module():
    return importlib.import_module("bandit_tool.core.matched_certification")


def _row(index, split):
    correct = index % 5 != 0
    true = "alpha" if index % 2 else "beta"
    pred = true if correct else ("beta" if true == "alpha" else "alpha")
    return {
        "split": split,
        "text": f"{split}-{index}",
        "true": true,
        "pred": pred,
        "conf": 0.95 if correct else 0.25,
        "margin": 0.8 if correct else 0.05,
        "entropy": 0.1 if correct else 0.9,
        "mc_disagree": 0.0 if correct else 1.0,
        "m2_agree": 1.0 if correct else 0.0,
        "m2_conf": 0.9 if correct else 0.2,
    }


def _trace(path):
    rows = [_row(index, "eval") for index in range(100)]
    rows += [_row(index, "test") for index in range(30)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_run_seed_emits_contract_matched_trace_artifact(tmp_path):
    module = load_module()
    trace = tmp_path / "trace.jsonl"
    source_sha256 = _trace(trace)
    dataset = module.load_trace_dataset(trace, name="toy")
    roles = module.split_eval_roles(dataset, seed=3)

    payload = module.run_seed(dataset, roles, seed=3, tau=0.8, delta=0.1)

    assert payload["source_sha256"] == source_sha256
    assert payload["feature_names"] == list(dataset.feature_names)
    assert payload["base_accuracy"] == pytest.approx(0.8)
    assert set(payload["role_sha256"]) == set(module.ROLE_NAMES)
    assert all(len(value) == 64 for value in payload["role_sha256"].values())
    assert payload["environment"]["python"]
    assert set(payload["methods"]) == {
        f"{score}:{certifier}"
        for score in module.SCORE_NAMES
        for certifier in module.certifiers.CERTIFIERS
    }
    for result in payload["methods"].values():
        assert REQUIRED_METRICS <= result.keys()
        assert result["coverage"] == pytest.approx(
            result["served_count"] / payload["test_count"]
        )
        assert isinstance(result["candidate_test_trace"], list)
        assert result["comparison_metadata"]["role_sha256"] == payload["role_sha256"]
        assert result["comparison_metadata"]["guarantee_contract"] == result["contract"]
        assert result["comparison_metadata"]["candidate_family"] in set(
            module.CERTIFIER_CANDIDATE_FAMILY.values()
        )
        assert result["comparison_metadata"]["candidate_grid"] == list(module.GRID)
        assert result["comparison_metadata"]["test_set_status"] == (
            module.TEST_SET_STATUS
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda roles: roles.__setitem__(
                "score_fit_B1", roles["planning_A"].copy()
            ),
            "roles must be disjoint",
        ),
        (
            lambda roles: roles.__setitem__(
                "certification_B2", roles["certification_B2"][1:]
            ),
            "cover eval rows exactly once",
        ),
        (
            lambda roles: roles.__setitem__(
                "planning_A",
                np.append(roles["planning_A"], roles["test"][0]),
            ),
            "non-eval row",
        ),
    ],
)
def test_run_seed_rejects_role_leakage_before_fitting(tmp_path, mutate, message):
    module = load_module()
    trace = tmp_path / "trace.jsonl"
    _trace(trace)
    dataset = module.load_trace_dataset(trace, name="toy")
    roles = {
        role: indices.copy()
        for role, indices in module.split_eval_roles(dataset, seed=3).items()
    }
    mutate(roles)

    with pytest.raises(ValueError, match=message):
        module.run_seed(dataset, roles, seed=3, tau=0.8, delta=0.1)
