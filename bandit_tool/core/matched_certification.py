"""Run contract-matched certifiers over immutable strong-model prediction traces."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Dict

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression

from bandit_tool.core import certifiers
from bandit_tool.core.contracts import EvaluationContract, evaluate_group_contract
from bandit_tool.core.traces import load_trace_dataset, split_eval_roles
from bandit_tool import paths


DEFAULT_OUTPUT_DIR = paths.RESULTS / "matched_certification"
ROLE_NAMES = ("planning_A", "score_fit_B1", "certification_B2", "test")
SCORE_NAMES = ("raw_confidence", "platt", "qhat")
GRID = tuple(np.linspace(0.0, 1.0, 51))
TEST_SET_STATUS = "shared_held_out_test_set_across_calibration_resplits"
CERTIFIER_CANDIDATE_FAMILY = {
    "ours_planned_fs": "fixed_grid_certification",
    "ours_planned_fs_nobuffer": "fixed_grid_certification",
    "ltt_bonferroni": "fixed_grid_certification",
    "ltt_holm": "fixed_grid_certification",
    "coin_cp": "planned_single_threshold",
    "coin_hoeffding": "fixed_grid_certification",
    "hoeffding_aggregate": "fixed_grid_aggregate",
}


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _role_sha256(dataset, roles):
    return {
        role: hashlib.sha256(
            json.dumps(
                [dataset.record_ids[index] for index in roles[role]],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        for role in ROLE_NAMES
    }


def _predict_probability(features, correct, target_features):
    """Fit on B1 only, with a deterministic constant fallback."""
    labels = np.asarray(correct, dtype=int)
    if len(labels) == 0:
        raise ValueError("score_fit_B1 is empty")
    if np.unique(labels).size == 1:
        return np.full(len(target_features), float(labels[0]))
    model = LogisticRegression(max_iter=2_000, random_state=0)
    model.fit(features, labels)
    return model.predict_proba(target_features)[:, 1]


def _group_statistics(predictions, correct, all_predictions):
    statistics = {}
    for group in np.unique(all_predictions):
        mask = predictions == group
        count = int(mask.sum())
        statistics[int(group)] = (
            float(np.asarray(correct, dtype=float)[mask].mean()) if count else 0.0,
            float(np.log1p(count)),
        )
    return statistics


def _qhat_features(features, predictions, statistics):
    extra = np.asarray(
        [statistics[int(group)] for group in predictions], dtype=float
    )
    return np.column_stack((features, extra))


def _candidate_test_trace(grid, score, correct):
    trace = []
    for threshold in grid:
        selected = score >= threshold
        count = int(selected.sum())
        errors = int((~correct[selected]).sum())
        trace.append(
            {
                "threshold": float(threshold),
                "calibration_selected_count": count,
                "calibration_error_count": errors,
            }
        )
    return trace


def _macro_metrics(labels, predictions, correct, acted):
    classes = np.unique(labels[labels >= 0])
    if not len(classes):
        return 0.0, 0.0
    f1, recall = [], []
    for group in classes:
        true_group = labels == group
        predicted_group = predictions == group
        true_positive = int((acted & correct & predicted_group).sum())
        false_positive = int((acted & ~correct & predicted_group).sum())
        false_negative = int((true_group & ~(acted & correct & predicted_group)).sum())
        precision = true_positive / max(true_positive + false_positive, 1)
        group_recall = true_positive / max(true_positive + false_negative, 1)
        f1.append(2 * precision * group_recall / max(precision + group_recall, 1e-12))
        recall.append(group_recall)
    return float(np.mean(f1)), float(np.mean(recall))


def _environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _validate_roles(dataset, roles):
    if tuple(roles) != ROLE_NAMES:
        raise ValueError(f"roles must be ordered exactly as {ROLE_NAMES}")
    indices = {role: np.asarray(roles[role], dtype=int) for role in ROLE_NAMES}
    if any(values.ndim != 1 for values in indices.values()):
        raise ValueError("role indices must be one-dimensional")
    if any(len(indices[role]) == 0 for role in ROLE_NAMES):
        raise ValueError("every role must contain at least one record")
    size = len(dataset.split)
    if any(
        np.any(values < 0) or np.any(values >= size) for values in indices.values()
    ):
        raise ValueError("role index is out of range")

    calibration_roles = ROLE_NAMES[:3]
    for role in calibration_roles:
        if not np.all(dataset.split[indices[role]] == "eval"):
            raise ValueError(f"{role} contains a non-eval row")
    expected_test = np.flatnonzero(dataset.split == "test")
    if not np.array_equal(np.sort(indices["test"]), expected_test):
        raise ValueError("test role must contain exactly the held-out test rows")

    calibration_indices = np.concatenate(
        [indices[role] for role in calibration_roles]
    )
    if len(np.unique(calibration_indices)) != len(calibration_indices):
        raise ValueError("roles must be disjoint")
    expected_eval = np.flatnonzero(dataset.split == "eval")
    if not np.array_equal(np.sort(calibration_indices), expected_eval):
        raise ValueError("calibration roles must cover eval rows exactly once")
    return indices


def run_seed(dataset, roles, seed, tau, delta) -> Dict[str, Any]:
    """Run all frozen-score, shared-certifier methods for one split seed."""
    if not 0 < tau <= 1 or not 0 < delta < 1:
        raise ValueError("tau must lie in (0, 1] and delta in (0, 1)")
    indices = _validate_roles(dataset, roles)

    labels, predictions, features = dataset.labels, dataset.predictions, dataset.features
    correct = labels == predictions
    planning, score_fit, certification, test = (
        indices["planning_A"],
        indices["score_fit_B1"],
        indices["certification_B2"],
        indices["test"],
    )
    statistics = _group_statistics(
        predictions[planning], correct[planning], predictions
    )
    score_sets = {
        "raw_confidence": features[:, :1],
        "platt": features[:, :1],
        "qhat": _qhat_features(features, predictions, statistics),
    }
    frozen_scores = {
        "raw_confidence": np.clip(features[:, 0], 0.0, 1.0),
        "platt": _predict_probability(
            score_sets["platt"][score_fit], correct[score_fit], score_sets["platt"]
        ),
        "qhat": _predict_probability(
            score_sets["qhat"][score_fit], correct[score_fit], score_sets["qhat"]
        ),
    }
    role_hashes = _role_sha256(dataset, roles)
    role_budget = {role: int(len(indices[role])) for role in ROLE_NAMES}
    contract = EvaluationContract(
        tau=tau,
        guarantee_unit="global_marginal",
        multiplicity_scope="single_global",
        delta=delta,
        traffic_mixture={
            "name": "immutable_held_out_test",
            "calibration_total": int(len(certification)),
            "deployment_total": int(len(test)),
        },
        adaptive_target_policy="fixed_tau",
        minimum_support_policy="report_only",
        minimum_support=0,
        tolerance=0.0,
        adaptation_status="frozen_offline",
        probe_accounting="not_applicable_no_probes",
    )
    methods = {}
    for score_name, score in frozen_scores.items():
        for certifier_name, certifier in certifiers.CERTIFIERS.items():
            certification_result = certifier(
                score[planning],
                correct[planning],
                score[certification],
                correct[certification],
                GRID,
                tau,
                delta,
            )
            threshold = certification_result["threshold"]
            certified = bool(certification_result["certified"])
            acted = (
                score[test] >= threshold
                if threshold is not None
                else np.zeros(len(test), dtype=bool)
            )
            audit = evaluate_group_contract(
                correct=correct[test].tolist(),
                acted=acted.tolist(),
                groups=predictions[test].tolist(),
                contract=contract,
                adaptive_targets={int(group): tau for group in np.unique(predictions)},
                all_groups=np.unique(predictions).tolist(),
                certified=certified,
            )
            f1, recall = _macro_metrics(
                labels[test], predictions[test], correct[test], acted
            )
            methods[f"{score_name}:{certifier_name}"] = {
                "F1": f1,
                "R": recall,
                "coverage": audit["coverage"],
                "global_precision": audit["global_precision"],
                "requested_floor_failures": audit["requested_floor_failures"],
                "dead_groups": audit["dead_groups"],
                "certified": audit["certified"],
                "no_certificate": audit["no_certificate"],
                "served_count": audit["served_count"],
                "contract": audit["contract"],
                "certification": _jsonable(certification_result),
                "candidate_test_trace": _candidate_test_trace(
                    GRID, score[certification], correct[certification]
                ),
                "comparison_metadata": {
                    "guarantee_contract": audit["contract"],
                    "role_sha256": role_hashes,
                    "role_budget": role_budget,
                    "candidate_family": CERTIFIER_CANDIDATE_FAMILY[certifier_name],
                    "candidate_grid": list(GRID),
                    "certifier": certifier_name,
                    "score": score_name,
                    "test_set_status": TEST_SET_STATUS,
                },
            }
    return {
        "experiment": "p0_strong_model_matched_trace",
        "dataset": dataset.name,
        "seed": int(seed),
        "tau": float(tau),
        "delta": float(delta),
        "source_sha256": dataset.source_sha256,
        "feature_names": list(dataset.feature_names),
        "base_accuracy": float(correct[test].mean()),
        "test_count": int(len(test)),
        "test_set_status": TEST_SET_STATUS,
        "role_sha256": role_hashes,
        "role_budget": role_budget,
        "environment": _environment(),
        "methods": methods,
    }


def _validate_output_dir(output_dir):
    output_dir = Path(output_dir).resolve()
    root = DEFAULT_OUTPUT_DIR.resolve()
    if output_dir != root and root not in output_dir.parents:
        raise ValueError(f"output-dir must be within {root}")
    return output_dir


def run(trace, dataset_name, seeds, tau, delta, output_dir=DEFAULT_OUTPUT_DIR, force=False):
    output_dir = _validate_output_dir(output_dir)
    dataset = load_trace_dataset(trace, name=dataset_name)
    outputs = [output_dir / f"{dataset_name}.seed-{seed}.json" for seed in range(seeds)]
    if not force:
        existing = [path for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"output exists; use --force: {existing[0]}")
    for seed, path in enumerate(outputs):
        payload = run_seed(dataset, split_eval_roles(dataset, seed), seed, tau, delta)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    paths = run(
        arguments.trace, arguments.dataset, arguments.seeds, arguments.tau,
        arguments.delta, arguments.output_dir, arguments.force,
    )
    print(f"wrote {len(paths)} artifacts under {paths[0].parent if paths else arguments.output_dir}")
