import importlib.util

import numpy as np
import pytest
from bandit_tool import paths

pytest.importorskip("torch")
pytest.importorskip("transformers")

MODULE = importlib.import_module("bandit_tool.tracegen.intent_deberta")


@pytest.mark.skipif(not (paths.DATA / "clinc150.json").exists(),
                    reason="needs the intent datasets (scripts/download_data.sh)")
def test_prepare_dataset_is_stable_and_complete():
    expected = {
        "clinc": (15000, 3200, 5500, 150),
        "banking": (7532, 2471, 3080, 77),
        "hwu": (11141, 5021, 4014, 60),
    }
    for name, counts in expected.items():
        data = MODULE.prepare_dataset(name)
        observed = (
            data["counts"]["train"],
            data["counts"]["eval"],
            data["counts"]["test"],
            data["counts"]["classes"],
        )
        assert observed == counts
        assert len(data["fingerprint"]) == 64
        assert data["classes"] == tuple(sorted(data["classes"]))


def test_trace_rows_preserve_schema_and_cross_model_signals():
    probabilities = np.asarray([[0.8, 0.2], [0.4, 0.6]])
    mc = np.asarray(
        [
            [[0.7, 0.3], [0.3, 0.7]],
            [[0.4, 0.6], [0.8, 0.2]],
        ]
    )
    auxiliary = np.asarray([[0.9, 0.1], [0.7, 0.3]])
    rows = list(
        MODULE.trace_rows(
            ("a", "b"),
            ("zero", "one"),
            "test",
            ("zero", "one"),
            probabilities,
            mc,
            auxiliary,
        )
    )
    assert rows[0]["pred"] == "zero"
    assert rows[0]["mc_disagree"] == pytest.approx(0.5)
    assert rows[0]["m2_agree"] == 1.0
    assert rows[1]["pred"] == "one"
    assert rows[1]["m2_agree"] == 0.0
    assert set(rows[0]) == {
        "split", "text", "true", "pred", "conf", "margin", "entropy",
        "mc_disagree", "m2_agree", "m2_conf",
    }


def test_frozen_seed_and_output_guards(tmp_path):
    with pytest.raises(ValueError, match="within"):
        MODULE.validate_output_root(tmp_path)
    with pytest.raises(ValueError, match="auxiliary seed"):
        MODULE.run_auxiliary("clinc", 99, MODULE.DEFAULT_OUTPUT_ROOT, None)
    with pytest.raises(ValueError, match="primary seeds"):
        MODULE.run_primary("clinc", 5, MODULE.DEFAULT_OUTPUT_ROOT, None)
