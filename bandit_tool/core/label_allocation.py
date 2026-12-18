"""Predeclared evaluation-label allocation study on immutable model traces.

The PAC lane compares fixed selective policies.  Score fitting and threshold
planning may share a development sample because all choices are frozen before
the independent certification sample is inspected.  Cross-fitted mixture
policies certify each fold-specific policy on its held-out fold and use a union
bound across folds (and classes for simultaneous class-conditional control).

SCoRE MDR/SDR and the test-label oracle are emitted in separate native and
diagnostic lanes because neither has the PAC fixed-policy contract.
"""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
import sklearn
from SCoRE import SCoRE_MDR, SCoRE_SDR

from bandit_tool.core import certifiers
from bandit_tool.core.matched_certification import (
    GRID,
    _group_statistics,
    _predict_probability,
    _qhat_features,
)
from bandit_tool.core.traces import load_trace_dataset, split_eval_roles
from bandit_tool import paths


DEFAULT_OUTPUT_DIR = paths.RESULTS / "label_allocation"
DEVELOPMENT_FRACTIONS = (0.20, 0.35, 0.40, 0.50, 0.65, 0.76)
CROSSFIT_FOLDS = (2, 5)
POPULATIONS = ("global", "per_class_marginal", "per_class_simultaneous")
SCORE_NAMES = ("raw_confidence", "qhat")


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


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json_gzip(path, payload):
    """Write deterministic compressed JSON (no filename or wall-clock header)."""
    encoded = (json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n").encode()
    with Path(path).open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0
        ) as compressed:
            compressed.write(encoded)


def _git_state(root):
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=False,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"], cwd=root, check=False,
        capture_output=True, text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def _environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "score_select": __import__("SCoRE").__version__,
    }


def _index_hash(dataset, indices):
    payload = [dataset.record_ids[int(index)] for index in indices]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def _fit_score(dataset, development, score_name):
    features = dataset.features
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    if score_name == "raw_confidence":
        return np.clip(features[:, 0], 0.0, 1.0)
    if score_name != "qhat":
        raise ValueError(f"unknown score: {score_name}")
    statistics = _group_statistics(
        predictions[development], correct[development], predictions
    )
    qhat_features = _qhat_features(features, predictions, statistics)
    return _predict_probability(
        qhat_features[development], correct[development], qhat_features
    )


def _fit_historical_score(dataset, roles, score_name):
    if score_name == "raw_confidence":
        return np.clip(dataset.features[:, 0], 0.0, 1.0)
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    planning = roles["planning_A"]
    score_fit = roles["score_fit_B1"]
    statistics = _group_statistics(
        predictions[planning], correct[planning], predictions
    )
    features = _qhat_features(dataset.features, predictions, statistics)
    return _predict_probability(features[score_fit], correct[score_fit], features)


def _units(dataset, population):
    if population == "global":
        return (0,)
    return tuple(sorted(int(value) for value in np.unique(dataset.predictions)))


def _unit_mask(dataset, indices, population, unit):
    if population == "global":
        return np.ones(len(indices), dtype=bool)
    return dataset.predictions[indices] == unit


def _certificate_level(delta, population, unit_count, fold_count=1):
    level = float(delta) / fold_count
    if population == "per_class_simultaneous":
        level /= unit_count
    return level


def _certify_units(dataset, plan, certification, score, population, tau, delta,
                   fold_count=1):
    correct = dataset.labels == dataset.predictions
    units = _units(dataset, population)
    level = _certificate_level(delta, population, len(units), fold_count)
    results = {}
    for unit in units:
        plan_mask = _unit_mask(dataset, plan, population, unit)
        cert_mask = _unit_mask(dataset, certification, population, unit)
        result = certifiers.planned_fixed_sequence_certify(
            score[plan][plan_mask], correct[plan][plan_mask],
            score[certification][cert_mask], correct[certification][cert_mask],
            tau, level, certifiers.cp_upper, grid=GRID,
        )
        result.update({
            "unit": int(unit),
            "calibration_delta": float(level),
            "planning_count": int(plan_mask.sum()),
            "certification_count": int(cert_mask.sum()),
        })
        results[int(unit)] = result
    return results


def _evaluate(dataset, test, score, population, certificates):
    predictions = dataset.predictions
    correct = dataset.labels == predictions
    acted = np.zeros(len(test), dtype=bool)
    certified_traffic = np.zeros(len(test), dtype=bool)
    unit_metrics = {}
    for unit, certificate in certificates.items():
        mask = _unit_mask(dataset, test, population, unit)
        threshold = certificate["threshold"]
        if threshold is not None:
            certified_traffic |= mask
            acted |= mask & (score[test] >= threshold)
        served = int((acted & mask).sum())
        support = int(mask.sum())
        unit_correct = int((acted & mask & correct[test]).sum())
        unit_metrics[str(unit)] = {
            "test_support": support,
            "served_count": served,
            "coverage": served / support if support else None,
            "precision": unit_correct / served if served else None,
        }
    served = int(acted.sum())
    precisions = [
        item["precision"] for item in unit_metrics.values()
        if item["precision"] is not None
    ]
    return {
        "coverage": served / len(test),
        "served_count": served,
        "global_precision": float(correct[test][acted].mean()) if served else None,
        "certified": any(item["threshold"] is not None for item in certificates.values()),
        "certified_units": sum(
            item["threshold"] is not None for item in certificates.values()
        ),
        "total_units": len(certificates),
        "certified_traffic_share": float(certified_traffic.mean()),
        "worst_available_unit_precision": min(precisions) if precisions else None,
        "unit_metrics": unit_metrics,
        "unit_certificates": certificates,
    }


def _run_split_policy(dataset, plan, score_fit, certification, test, score_name,
                      population, tau, delta, allocation_name):
    if allocation_name == "historical_40_36_24":
        roles = {
            "planning_A": plan,
            "score_fit_B1": score_fit,
            "certification_B2": certification,
        }
        score = _fit_historical_score(dataset, roles, score_name)
    else:
        if not np.array_equal(plan, score_fit):
            raise ValueError("two-way development must serve score-fit and planning")
        score = _fit_score(dataset, plan, score_name)
    certificates = _certify_units(
        dataset, plan, certification, score, population, tau, delta
    )
    result = _evaluate(dataset, test, score, population, certificates)
    result.update({
        "lane": "pac_fixed_policy",
        "allocation": allocation_name,
        "score": score_name,
        "population": population,
        "tau": float(tau),
        "delta": float(delta),
        "guarantee_scope": (
            "simultaneous_familywise_across_classes"
            if population == "per_class_simultaneous"
            else "marginal_per_class_not_simultaneous"
            if population == "per_class_marginal"
            else "global_marginal"
        ),
        "role_counts": {
            "planning": len(plan), "score_fit": len(score_fit),
            "certification": len(certification), "test": len(test),
        },
        "role_sha256": {
            "planning": _index_hash(dataset, plan),
            "score_fit": _index_hash(dataset, score_fit),
            "certification": _index_hash(dataset, certification),
            "test": _index_hash(dataset, test),
        },
    })
    return result


def _run_crossfit_policy(dataset, eval_indices, test, seed, folds, score_name,
                         population, tau, delta):
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(eval_indices)
    certification_folds = [np.asarray(part, dtype=int) for part in np.array_split(shuffled, folds)]
    assignment = np.random.default_rng(10_000_019 + seed + 1_009 * folds).integers(
        0, folds, size=len(test)
    )
    correct = dataset.labels == dataset.predictions
    acted = np.zeros(len(test), dtype=bool)
    certified_traffic = np.zeros(len(test), dtype=bool)
    fold_results = []
    units = _units(dataset, population)
    unit_served = {unit: 0 for unit in units}
    unit_correct = {unit: 0 for unit in units}
    unit_support = {
        unit: int(_unit_mask(dataset, test, population, unit).sum()) for unit in units
    }
    certified_unit_folds = {unit: 0 for unit in units}
    for fold_index, certification in enumerate(certification_folds):
        development = np.concatenate([
            values for index, values in enumerate(certification_folds)
            if index != fold_index
        ])
        score = _fit_score(dataset, development, score_name)
        certificates = _certify_units(
            dataset, development, certification, score, population, tau, delta,
            fold_count=folds,
        )
        assigned = assignment == fold_index
        fold_acted = np.zeros(len(test), dtype=bool)
        fold_certified_traffic = np.zeros(len(test), dtype=bool)
        for unit, certificate in certificates.items():
            unit_mask = _unit_mask(dataset, test, population, unit)
            threshold = certificate["threshold"]
            if threshold is not None:
                certified_unit_folds[unit] += 1
                fold_certified_traffic |= assigned & unit_mask
                fold_acted |= assigned & unit_mask & (score[test] >= threshold)
        acted |= fold_acted
        certified_traffic |= fold_certified_traffic
        for unit in units:
            unit_mask = _unit_mask(dataset, test, population, unit)
            unit_served[unit] += int((fold_acted & unit_mask).sum())
            unit_correct[unit] += int((fold_acted & unit_mask & correct[test]).sum())
        fold_results.append({
            "fold": fold_index,
            "development_count": len(development),
            "certification_count": len(certification),
            "development_sha256": _index_hash(dataset, development),
            "certification_sha256": _index_hash(dataset, certification),
            "unit_certificates": certificates,
        })
    served = int(acted.sum())
    unit_metrics = {
        str(unit): {
            "test_support": unit_support[unit],
            "served_count": unit_served[unit],
            "coverage": unit_served[unit] / unit_support[unit] if unit_support[unit] else None,
            "precision": (
                unit_correct[unit] / unit_served[unit] if unit_served[unit] else None
            ),
            "certified_folds": certified_unit_folds[unit],
        }
        for unit in units
    }
    precisions = [
        item["precision"] for item in unit_metrics.values()
        if item["precision"] is not None
    ]
    return {
        "lane": "pac_crossfit_mixture_policy",
        "allocation": f"crossfit_{folds}_fold",
        "score": score_name,
        "population": population,
        "tau": float(tau),
        "delta": float(delta),
        "guarantee_scope": (
            "simultaneous_familywise_across_folds_and_classes"
            if population == "per_class_simultaneous"
            else "marginal_per_class_union_bound_across_folds"
            if population == "per_class_marginal"
            else "global_union_bound_across_folds"
        ),
        "deployment_assignment": "seeded_random_fold_independent_of_all_data",
        "coverage": served / len(test),
        "served_count": served,
        "global_precision": float(correct[test][acted].mean()) if served else None,
        "certified": any(value > 0 for value in certified_unit_folds.values()),
        "certified_units": sum(value > 0 for value in certified_unit_folds.values()),
        "all_folds_certified_units": sum(value == folds for value in certified_unit_folds.values()),
        "total_units": len(units),
        "certified_policy_units": sum(certified_unit_folds.values()),
        "total_policy_units": folds * len(units),
        "certified_traffic_share": float(certified_traffic.mean()),
        "worst_available_unit_precision": min(precisions) if precisions else None,
        "unit_metrics": unit_metrics,
        "folds": fold_results,
    }


def run_seed(dataset, seed, tau, delta):
    eval_indices = np.flatnonzero(dataset.split == "eval")
    test = np.flatnonzero(dataset.split == "test")
    historical = split_eval_roles(dataset, seed)
    methods = {}
    for score_name in SCORE_NAMES:
        for population in POPULATIONS:
            key = f"{score_name}:historical_40_36_24:{population}"
            methods[key] = _run_split_policy(
                dataset, historical["planning_A"], historical["score_fit_B1"],
                historical["certification_B2"], test, score_name, population,
                tau, delta, "historical_40_36_24",
            )
    shuffled = np.random.default_rng(seed).permutation(eval_indices)
    for fraction in DEVELOPMENT_FRACTIONS:
        development_count = int(fraction * len(shuffled))
        development = shuffled[:development_count]
        certification = shuffled[development_count:]
        allocation = f"two_way_dev_{int(round(100 * fraction)):02d}"
        for score_name in SCORE_NAMES:
            for population in POPULATIONS:
                key = f"{score_name}:{allocation}:{population}"
                methods[key] = _run_split_policy(
                    dataset, development, development, certification, test,
                    score_name, population, tau, delta, allocation,
                )
    for folds in CROSSFIT_FOLDS:
        for score_name in SCORE_NAMES:
            for population in POPULATIONS:
                key = f"{score_name}:crossfit_{folds}_fold:{population}"
                methods[key] = _run_crossfit_policy(
                    dataset, eval_indices, test, seed, folds, score_name,
                    population, tau, delta,
                )
    return {
        "experiment": "p0_iclr2027_allocation_efficiency",
        "dataset": dataset.name,
        "seed": int(seed),
        "tau": float(tau),
        "delta": float(delta),
        "source_sha256": dataset.source_sha256,
        "eval_count": len(eval_indices),
        "test_count": len(test),
        "test_sha256": _index_hash(dataset, test),
        "methods": methods,
    }


def _native_result(dataset, selected, contract, tau):
    test = np.flatnonzero(dataset.split == "test")
    correct = dataset.labels == dataset.predictions
    selected = np.asarray(selected, dtype=int)
    acted = np.zeros(len(test), dtype=bool)
    acted[selected] = True
    errors = ~correct[test]
    served = int(acted.sum())
    return {
        "lane": "score_native_expected_risk",
        "contract": contract,
        "alpha": 1.0 - tau,
        "coverage": served / len(test),
        "served_count": served,
        "realized_marginal_error_mass": float((errors & acted).mean()),
        "realized_selective_error": float(errors[acted].mean()) if served else 0.0,
        "realized_precision": float(correct[test][acted].mean()) if served else None,
    }


def _score_native(dataset, tau):
    calibration = np.flatnonzero(dataset.split == "eval")
    test = np.flatnonzero(dataset.split == "test")
    correct = dataset.labels == dataset.predictions
    risk_score = 1.0 - np.clip(dataset.features[:, 0], 0.0, 1.0)
    losses = (~correct[calibration]).astype(float)
    alpha = 1.0 - tau
    methods = {}
    mdr = SCoRE_MDR((losses, risk_score[calibration]), risk_score[test], alpha, alpha)
    sdr = SCoRE_SDR((losses, risk_score[calibration]), risk_score[test], alpha, alpha)
    methods["raw_confidence:score_mdr:global"] = _native_result(
        dataset, mdr, "MDR=E[L*deploy]", tau
    )
    methods["raw_confidence:score_sdr:global"] = _native_result(
        dataset, sdr, "SDR=E[sum(L*deploy)/max(1,sum(deploy))]", tau
    )
    for method in methods.values():
        method.update({
            "score": "raw_confidence",
            "calibration_count": len(calibration),
            "test_count": len(test),
            "gamma": alpha,
            "package": "score-select==0.1.1",
            "exchangeability_scope": "global_calibration_and_test",
        })
    return methods


def _oracle_units(dataset, score, population, tau):
    test = np.flatnonzero(dataset.split == "test")
    correct = dataset.labels == dataset.predictions
    certificates = {}
    for unit in _units(dataset, population):
        mask = _unit_mask(dataset, test, population, unit)
        best = None
        best_count = -1
        for threshold in GRID:
            selected = mask & (score[test] >= threshold)
            count = int(selected.sum())
            precision = float(correct[test][selected].mean()) if count else None
            if count and precision >= tau and count > best_count:
                best, best_count = float(threshold), count
        certificates[int(unit)] = {
            "unit": int(unit), "threshold": best,
            "certified": best is not None, "no_certificate": best is None,
            "selection_source": "held_out_test_labels_non_deployable",
        }
    result = _evaluate(dataset, test, score, population, certificates)
    result.update({
        "lane": "diagnostic_test_label_oracle",
        "population": population,
        "tau": float(tau),
        "guarantee_scope": "none_test_labels_used_for_selection",
    })
    return result


def _diagnostic_oracles(dataset, tau):
    evaluation = np.flatnonzero(dataset.split == "eval")
    methods = {}
    for score_name in SCORE_NAMES:
        score = _fit_score(dataset, evaluation, score_name)
        for population in POPULATIONS:
            key = f"{score_name}:test_label_oracle:{population}"
            methods[key] = _oracle_units(dataset, score, population, tau)
            methods[key]["score"] = score_name
            methods[key]["score_fit_count"] = len(evaluation)
    return methods


def _validate_output_dir(output_dir):
    output_dir = Path(output_dir).resolve()
    root = DEFAULT_OUTPUT_DIR.resolve()
    if output_dir != root and root not in output_dir.parents:
        raise ValueError(f"output-dir must be within {root}")
    return output_dir


def run(trace, dataset_name, seeds, tau, delta, output_dir=DEFAULT_OUTPUT_DIR,
        force=False):
    output_dir = _validate_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_trace_dataset(trace, name=dataset_name)
    root = paths.ROOT
    common = {
        "environment": _environment(),
        "git": _git_state(root),
        "uv_lock_sha256": _sha256(root / "uv.lock"),
        "source_sha256": {
            "trace": dataset.source_sha256,
            "runner": _sha256(Path(__file__)),
            "certifiers": _sha256(paths.PACKAGE / "core/certifiers.py"),
            "trace_dataset": _sha256(paths.PACKAGE / "core/traces.py"),
        },
    }
    outputs = [
        output_dir / f"{dataset_name}.seed-{seed}.json.gz" for seed in range(seeds)
    ]
    native_path = output_dir / f"{dataset_name}.native.json.gz"
    all_outputs = outputs + [native_path]
    if not force:
        existing = [path for path in all_outputs if path.exists()]
        if existing:
            raise FileExistsError(f"output exists; use --force: {existing[0]}")
    for seed, path in enumerate(outputs):
        payload = {**common, **run_seed(dataset, seed, tau, delta)}
        _write_json_gzip(path, payload)
    native_payload = {
        "experiment": "p0_iclr2027_allocation_native_and_oracle_lanes",
        "dataset": dataset_name,
        "tau": float(tau),
        "delta": float(delta),
        **common,
        "score_native_methods": _score_native(dataset, tau),
        "diagnostic_oracles": _diagnostic_oracles(dataset, tau),
    }
    _write_json_gzip(native_path, native_payload)
    return all_outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    paths = run(
        arguments.trace, arguments.dataset, arguments.seeds, arguments.tau,
        arguments.delta, arguments.output_dir, arguments.force,
    )
    print(f"wrote {len(paths)} artifacts under {paths[0].parent}")
