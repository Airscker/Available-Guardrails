"""Controlled distribution-shift study on frozen independent CLINC traces.

The protocol was fixed before execution.
Model seed is the independent unit; resplit/stream seeds are repeated measures.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom, binomtest
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bandit_tool.core import certifiers
from bandit_tool.core import label_allocation as allocation
from bandit_tool.intent.outer_replication import hierarchical_summary, sha256_file
from bandit_tool.core.matched_certification import GRID
from bandit_tool.core.traces import load_trace_dataset
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
TRACE_ROOT = paths.MODELS / "deberta" / "traces"
DEFAULT_ROOT = paths.RESULTS / "controlled_shift"
MODEL_SEEDS = tuple(range(5))
RESPLIT_SEEDS = tuple(range(30))
SOURCE_OOS_PREVALENCE = 0.0625
LABEL_PRIOR_LEVELS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
CONDITIONAL_LEVELS = (0.025, 0.05, 0.10)
TAU = 0.90
DELTA = 0.10
CALIBRATION_SIZE = 1_200
PLANNING_SIZE = 240
UNLABELED_TARGET_SIZE = 1_200
MONITOR_MAX_LABELS = 2_000
MONITOR_STEP = 50
MONITOR_PROBE_RATE = 0.05
MONITOR_FAMILYWISE_ALPHA = 0.01
MONITOR_CHECKPOINTS = tuple(range(MONITOR_STEP, MONITOR_MAX_LABELS + 1,
                                  MONITOR_STEP))
MONITOR_TEST_LEVEL = MONITOR_FAMILYWISE_ALPHA / (2 * len(MONITOR_CHECKPOINTS))
BOOTSTRAP_REPLICATES = 20_000
METHODS = (
    "stale", "matched_recalibration", "oracle_importance_rejection",
    "estimated_importance_rejection", "conservative_abstention",
    "expiration_then_recertification",
)


def stable_seed(*parts) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def stable_uniform(record_id: str, namespace: str) -> float:
    value = stable_seed(record_id, namespace)
    return value / 2**64


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json_gzip(path: Path, payload) -> None:
    encoded = (json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                           compresslevel=9, mtime=0) as compressed:
            compressed.write(encoded)


def read_json_gzip(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def git_state():
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def validate_root(root: Path) -> Path:
    root = Path(root).resolve()
    expected = DEFAULT_ROOT.resolve()
    if root != expected and expected not in root.parents:
        raise ValueError(f"root must be within {expected}")
    return root


def trace_path(model_seed: int) -> Path:
    return TRACE_ROOT / f"deberta-clinc.model-seed-{model_seed}.jsonl"


def raw_path(root: Path, model_seed: int) -> Path:
    return root / "raw" / f"clinc.model-seed-{model_seed}.json.gz"


def hash_ids(dataset, indices) -> str:
    ids = [dataset.record_ids[int(index)] for index in indices]
    return hashlib.sha256(
        json.dumps(ids, separators=(",", ":")).encode()
    ).hexdigest()


def deployment_pools(dataset):
    """Split test rows in half within OOS status using record-only hashes."""
    test = np.flatnonzero(dataset.split == "test")
    result = {"calibration": {}, "evaluation": {}}
    for group, mask in (
        ("in_scope", dataset.labels[test] != -1),
        ("oos", dataset.labels[test] == -1),
    ):
        group_indices = test[mask]
        ordered = sorted(
            (int(index) for index in group_indices),
            key=lambda index: hashlib.sha256(
                f"deployment-pool\x1f{dataset.record_ids[index]}".encode()
            ).digest(),
        )
        midpoint = len(ordered) // 2
        result["calibration"][group] = np.asarray(ordered[:midpoint], dtype=int)
        result["evaluation"][group] = np.asarray(ordered[midpoint:], dtype=int)
    return result


def draw_mixture(pools, oos_prevalence: float, size: int, seed: int):
    """Draw iid rows from an empirical two-component mixture."""
    if not 0 <= oos_prevalence <= 1:
        raise ValueError("oos prevalence must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    is_oos = rng.random(size) < oos_prevalence
    result = np.empty(size, dtype=int)
    for status, key in ((False, "in_scope"), (True, "oos")):
        positions = np.flatnonzero(is_oos == status)
        result[positions] = rng.choice(pools[key], size=len(positions), replace=True)
    return result


def conditional_correctness(dataset, severity: float) -> np.ndarray:
    """Apply the frozen high-confidence outcome-drift mechanism."""
    if severity < 0 or severity > 0.5:
        raise ValueError("conditional severity must lie in [0, 0.5]")
    correct = np.asarray(dataset.labels == dataset.predictions).copy()
    in_scope_correct = (dataset.labels != -1) & correct
    raw_confidence = dataset.features[:, 0]
    eligible = np.zeros(len(correct), dtype=bool)
    for predicted_class in np.unique(dataset.predictions[in_scope_correct]):
        class_mask = in_scope_correct & (dataset.predictions == predicted_class)
        median = np.median(raw_confidence[class_mask])
        eligible |= class_mask & (raw_confidence > median)
    flips = np.asarray([
        stable_uniform(record_id, "conditional-error-shift") < 2 * severity
        for record_id in dataset.record_ids
    ])
    correct[eligible & flips] = False
    return correct


def scenario_correctness(dataset, shift_type: str, severity: float):
    if shift_type == "conditional_error":
        return conditional_correctness(dataset, severity)
    if shift_type in {"baseline", "label_prior"}:
        return np.asarray(dataset.labels == dataset.predictions)
    raise ValueError(f"unknown shift type: {shift_type}")


def certify(score, correct, indices):
    plan = indices[:PLANNING_SIZE]
    calibration = indices[PLANNING_SIZE:]
    result = certifiers.planned_fixed_sequence_certify(
        score[plan], correct[plan], score[calibration], correct[calibration],
        TAU, DELTA, certifiers.cp_upper, grid=GRID,
    )
    return {
        "threshold": result["threshold"],
        "certified": result["certified"],
        "selected_count": result["selected_count"],
        "error_count": result["error_count"],
        "upper_error_bound": result["upper_error_bound"],
        "planned_start": result["planned_start"],
        "planned_grid_start": result["planned_grid_start"],
        "tests_attempted": result["tests_attempted"],
        "first_failure": result["first_failure"],
        "planning_count": len(plan),
        "certification_count": len(calibration),
    }


def rejection_sample(indices, weights, seed: int):
    weights = np.asarray(weights, dtype=float)
    if len(indices) != len(weights) or np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("invalid rejection weights")
    maximum = float(weights.max(initial=0.0))
    if maximum <= 0:
        return np.asarray([], dtype=int)
    keep = np.random.default_rng(seed).random(len(indices)) < weights / maximum
    return np.asarray(indices)[keep]


def recertify_by_rejection(score, correct, source_draw, weights, seed: int):
    plan = rejection_sample(
        source_draw[:PLANNING_SIZE], weights[:PLANNING_SIZE],
        stable_seed(seed, "plan"),
    )
    calibration = rejection_sample(
        source_draw[PLANNING_SIZE:], weights[PLANNING_SIZE:],
        stable_seed(seed, "calibration"),
    )
    result = certifiers.planned_fixed_sequence_certify(
        score[plan], correct[plan], score[calibration], correct[calibration],
        TAU, DELTA, certifiers.cp_upper, grid=GRID,
    )
    return {
        "threshold": result["threshold"],
        "certified": result["certified"],
        "selected_count": result["selected_count"],
        "error_count": result["error_count"],
        "upper_error_bound": result["upper_error_bound"],
        "planned_start": result["planned_start"],
        "planned_grid_start": result["planned_grid_start"],
        "tests_attempted": result["tests_attempted"],
        "first_failure": result["first_failure"],
        "planning_count": len(plan),
        "certification_count": len(calibration),
        "effective_sample_fraction": len(np.concatenate((plan, calibration))) / len(source_draw),
    }


def oracle_weights(dataset, source_draw, shift_type: str, oos_prevalence: float):
    if shift_type == "label_prior":
        return np.where(
            dataset.labels[source_draw] == -1,
            oos_prevalence / SOURCE_OOS_PREVALENCE,
            (1 - oos_prevalence) / (1 - SOURCE_OOS_PREVALENCE),
        )
    return np.ones(len(source_draw))


def estimated_weights(dataset, source_draw, target_unlabeled, seed: int):
    source_features = dataset.features[source_draw]
    target_features = dataset.features[target_unlabeled]
    features = np.vstack((source_features, target_features))
    domains = np.concatenate((
        np.zeros(len(source_features), dtype=int),
        np.ones(len(target_features), dtype=int),
    ))
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1_000, solver="liblinear", random_state=seed),
    )
    model.fit(features, domains)
    target_probability = np.clip(
        model.predict_proba(source_features)[:, 1], 1e-6, 1 - 1e-6
    )
    prior_correction = len(source_features) / len(target_features)
    weights = target_probability / (1 - target_probability) * prior_correction
    return np.clip(weights, 0.05, 20.0)


def evaluate_threshold(dataset, pools, score, correct, threshold,
                       oos_prevalence: float):
    if threshold is None:
        return {
            "coverage": 0.0, "realized_precision": None,
            "precision_shortfall": None, "served_probability_mass": 0.0,
            "correct_served_probability_mass": 0.0,
        }
    served_mass = 0.0
    correct_mass = 0.0
    for key, probability in (
        ("in_scope", 1 - oos_prevalence), ("oos", oos_prevalence)
    ):
        indices = pools[key]
        acted = score[indices] >= threshold
        served_mass += probability * float(acted.mean())
        correct_mass += probability * float((acted & correct[indices]).mean())
    precision = correct_mass / served_mass if served_mass else None
    return {
        "coverage": served_mass,
        "realized_precision": precision,
        "precision_shortfall": (
            max(0.0, TAU - precision) if precision is not None else None
        ),
        "served_probability_mass": served_mass,
        "correct_served_probability_mass": correct_mass,
    }


def monitor_shift(dataset, pools, score, correct, stale_threshold,
                  oos_prevalence: float, seed: int):
    stream = draw_mixture(
        pools, oos_prevalence, MONITOR_MAX_LABELS, stable_seed(seed, "stream")
    )
    oos = dataset.labels[stream] == -1
    selected = (
        np.zeros(len(stream), dtype=bool) if stale_threshold is None
        else score[stream] >= stale_threshold
    )
    errors = selected & ~correct[stream]
    detection = None
    history = []
    for checkpoint in MONITOR_CHECKPOINTS:
        mixture_p = float(binomtest(
            int(oos[:checkpoint].sum()), checkpoint,
            SOURCE_OOS_PREVALENCE, alternative="two-sided",
        ).pvalue)
        selected_count = int(selected[:checkpoint].sum())
        error_count = int(errors[:checkpoint].sum())
        error_p = (
            float(binom.sf(error_count - 1, selected_count, 1 - TAU))
            if selected_count else 1.0
        )
        triggered = mixture_p <= MONITOR_TEST_LEVEL or error_p <= MONITOR_TEST_LEVEL
        history.append({
            "labels": checkpoint, "oos_count": int(oos[:checkpoint].sum()),
            "selected_count": selected_count, "error_count": error_count,
            "mixture_pvalue": mixture_p, "selected_error_pvalue": error_p,
            "triggered": triggered,
        })
        if triggered:
            detection = {
                "labels": checkpoint,
                "signal": (
                    "both" if mixture_p <= MONITOR_TEST_LEVEL
                    and error_p <= MONITOR_TEST_LEVEL
                    else "mixture" if mixture_p <= MONITOR_TEST_LEVEL
                    else "selected_error"
                ),
            }
            break
    detected = detection is not None
    labels = detection["labels"] if detected else MONITOR_MAX_LABELS
    return {
        "detected_by_2000": detected,
        "detection_labels": detection["labels"] if detected else None,
        "detection_labels_capped": labels,
        "detection_signal": detection["signal"] if detected else None,
        "detection_traffic_capped": labels / MONITOR_PROBE_RATE,
        "monitor_test_level": MONITOR_TEST_LEVEL,
        "last_checkpoint": history[-1],
    }


def method_result(dataset, pools, score, correct, certificate,
                  oos_prevalence, *, target_labels=0, target_unlabeled=0,
                  traffic_until_ready=0.0, diagnostic=False):
    result = evaluate_threshold(
        dataset, pools, score, correct, certificate["threshold"], oos_prevalence
    )
    result.update({
        "feasible": bool(certificate["certified"]),
        "threshold": certificate["threshold"],
        "certificate": certificate,
        "target_label_cost": target_labels,
        "target_unlabeled_cost": target_unlabeled,
        "traffic_until_ready": traffic_until_ready,
        "diagnostic": diagnostic,
    })
    return result


def scenario_specs():
    specs = [{
        "name": "baseline", "shift_type": "baseline",
        "oos_prevalence": SOURCE_OOS_PREVALENCE, "severity": 0.0,
    }]
    specs.extend({
        "name": f"label_prior_p{prevalence:.4f}",
        "shift_type": "label_prior", "oos_prevalence": prevalence,
        "severity": 0.0,
    } for prevalence in LABEL_PRIOR_LEVELS)
    specs.extend({
        "name": f"conditional_s{severity:.3f}",
        "shift_type": "conditional_error",
        "oos_prevalence": SOURCE_OOS_PREVALENCE, "severity": severity,
    } for severity in CONDITIONAL_LEVELS)
    return specs


def run_resplit(dataset, pools, model_seed: int, resplit_seed: int):
    eval_indices = np.flatnonzero(dataset.split == "eval")
    development = np.random.default_rng(resplit_seed).permutation(eval_indices)[
        :int(0.20 * len(eval_indices))
    ]
    score = allocation._fit_score(dataset, development, "qhat")
    base_correct = np.asarray(dataset.labels == dataset.predictions)
    source_draw = draw_mixture(
        pools["calibration"], SOURCE_OOS_PREVALENCE, CALIBRATION_SIZE,
        stable_seed("source", model_seed, resplit_seed),
    )
    source_certificate = certify(score, base_correct, source_draw)
    scenarios = {}
    for spec in scenario_specs():
        name = spec["name"]
        shift_type = spec["shift_type"]
        prevalence = spec["oos_prevalence"]
        severity = spec["severity"]
        scenario_seed = stable_seed("scenario", model_seed, resplit_seed, name)
        correct = scenario_correctness(dataset, shift_type, severity)
        target_draw = draw_mixture(
            pools["calibration"], prevalence, CALIBRATION_SIZE,
            stable_seed(scenario_seed, "target-labeled"),
        )
        matched_certificate = certify(score, correct, target_draw)
        target_unlabeled = draw_mixture(
            pools["evaluation"], prevalence, UNLABELED_TARGET_SIZE,
            stable_seed(scenario_seed, "target-unlabeled"),
        )
        oracle_certificate = recertify_by_rejection(
            score, base_correct, source_draw,
            oracle_weights(dataset, source_draw, shift_type, prevalence),
            stable_seed(scenario_seed, "oracle-rejection"),
        )
        estimated = estimated_weights(
            dataset, source_draw, target_unlabeled,
            stable_seed(scenario_seed, "domain-classifier") % (2**31 - 1),
        )
        estimated_certificate = recertify_by_rejection(
            score, base_correct, source_draw, estimated,
            stable_seed(scenario_seed, "estimated-rejection"),
        )
        monitor = monitor_shift(
            dataset, pools["evaluation"], score, correct,
            source_certificate["threshold"], prevalence,
            stable_seed(scenario_seed, "monitor"),
        )
        methods = {
            "stale": method_result(
                dataset, pools["evaluation"], score, correct,
                source_certificate, prevalence,
            ),
            "matched_recalibration": method_result(
                dataset, pools["evaluation"], score, correct,
                matched_certificate, prevalence, target_labels=CALIBRATION_SIZE,
                traffic_until_ready=CALIBRATION_SIZE,
            ),
            "oracle_importance_rejection": method_result(
                dataset, pools["evaluation"], score, correct,
                oracle_certificate, prevalence, diagnostic=True,
            ),
            "estimated_importance_rejection": method_result(
                dataset, pools["evaluation"], score, correct,
                estimated_certificate, prevalence,
                target_unlabeled=UNLABELED_TARGET_SIZE,
            ),
            "conservative_abstention": method_result(
                dataset, pools["evaluation"], score, correct,
                {"threshold": None, "certified": False,
                 "reason": "outside_declared_distribution_contract"},
                prevalence,
            ),
        }
        recertified = monitor["detected_by_2000"]
        workflow_certificate = matched_certificate if recertified else source_certificate
        methods["expiration_then_recertification"] = method_result(
            dataset, pools["evaluation"], score, correct,
            workflow_certificate, prevalence,
            target_labels=(
                monitor["detection_labels_capped"]
                + (CALIBRATION_SIZE if recertified else 0)
            ),
            traffic_until_ready=(
                monitor["detection_traffic_capped"]
                + (CALIBRATION_SIZE if recertified else 0)
            ),
        )
        methods["expiration_then_recertification"].update({
            "recertified": recertified,
            "monitor": monitor,
            "pre_expiration_stale_metrics": methods["stale"],
        })
        scenarios[name] = {
            **spec,
            "correctness_rate_evaluation": (
                (1 - prevalence) * correct[pools["evaluation"]["in_scope"]].mean()
                + prevalence * correct[pools["evaluation"]["oos"]].mean()
            ),
            "target_draw_oos_count": int((dataset.labels[target_draw] == -1).sum()),
            "target_draw_sha256": hash_ids(dataset, target_draw),
            "target_unlabeled_oos_count": int(
                (dataset.labels[target_unlabeled] == -1).sum()
            ),
            "estimated_weight_summary": {
                "minimum": float(estimated.min()),
                "median": float(np.median(estimated)),
                "maximum": float(estimated.max()),
                "mean": float(estimated.mean()),
            },
            "methods": methods,
        }
    return {
        "resplit_seed": resplit_seed,
        "development_count": len(development),
        "development_sha256": hash_ids(dataset, development),
        "source_draw_oos_count": int((dataset.labels[source_draw] == -1).sum()),
        "source_draw_sha256": hash_ids(dataset, source_draw),
        "source_certificate": source_certificate,
        "scenarios": scenarios,
    }


def run_model(root: Path, model_seed: int, force=False):
    root = validate_root(root)
    if model_seed not in MODEL_SEEDS:
        raise ValueError("model seed is outside the frozen design")
    output = raw_path(root, model_seed)
    if output.exists() and not force:
        raise FileExistsError(f"output exists; use --force: {output}")
    started = time.perf_counter()
    source = trace_path(model_seed)
    dataset = load_trace_dataset(source, name=f"deberta-clinc-model-seed-{model_seed}")
    pools = deployment_pools(dataset)
    payload = {
        "schema_version": 1,
        "experiment": "iclr2027_controlled_distribution_shift",
        "model_seed": model_seed,
        "independent_unit": "fine_tuned_model_seed",
        "repeated_measure": "score_fit_calibration_and_stream_seed_nested_within_model",
        "source_trace": {
            "path": str(source.relative_to(PROJECT_ROOT)),
            "sha256": dataset.source_sha256,
        },
        "design": {
            "tau": TAU, "delta": DELTA,
            "source_oos_prevalence": SOURCE_OOS_PREVALENCE,
            "calibration_size": CALIBRATION_SIZE,
            "planning_size": PLANNING_SIZE,
            "monitor_probe_rate": MONITOR_PROBE_RATE,
            "monitor_max_labels": MONITOR_MAX_LABELS,
            "monitor_test_level": MONITOR_TEST_LEVEL,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "pool_counts": {
            role: {group: len(indices) for group, indices in groups.items()}
            for role, groups in pools.items()
        },
        "pool_sha256": {
            role: {group: hash_ids(dataset, indices) for group, indices in groups.items()}
            for role, groups in pools.items()
        },
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "git": git_state(),
        "uv_lock_sha256": sha256_file(PROJECT_ROOT / "uv.lock"),
        "runner_sha256": sha256_file(Path(__file__)),
        "dependency_sha256": {
            name: sha256_file(paths.PACKAGE / name)
            for name in (
                "core/certifiers.py", "core/label_allocation.py",
                "core/matched_certification.py", "core/traces.py",
            )
        },
        "resplits": [
            run_resplit(dataset, pools, model_seed, seed) for seed in RESPLIT_SEEDS
        ],
    }
    payload["runtime_seconds"] = time.perf_counter() - started
    write_json_gzip(output, payload)
    print(f"wrote {output}")
    return output


def collect_arrays(rows, scenario, method, metric):
    arrays = []
    for row in rows:
        values = []
        for resplit in row["resplits"]:
            value = resplit["scenarios"][scenario]["methods"][method].get(metric)
            if value is not None:
                values.append(float(value))
        arrays.append(values)
    return arrays


def paired_arrays(rows, scenario, method, baseline, metric):
    arrays = []
    for row in rows:
        values = []
        for resplit in row["resplits"]:
            methods = resplit["scenarios"][scenario]["methods"]
            left = methods[method].get(metric)
            right = methods[baseline].get(metric)
            if left is not None and right is not None:
                values.append(float(left) - float(right))
        arrays.append(values)
    return arrays


def aggregate(root: Path, force=False):
    root = validate_root(root)
    output = root / "aggregate_controlled_shift.json"
    csv_output = root / "controlled_shift_source.csv"
    if (output.exists() or csv_output.exists()) and not force:
        raise FileExistsError("aggregate output exists; use --force")
    paths = [raw_path(root, seed) for seed in MODEL_SEEDS]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("all five frozen model artifacts are required")
    rows = [read_json_gzip(path) for path in paths]
    if [row["model_seed"] for row in rows] != list(MODEL_SEEDS):
        raise ValueError("model seeds do not match the frozen design")
    specs = scenario_specs()
    summaries = {}
    counter = 0
    metrics = (
        "coverage", "realized_precision", "precision_shortfall", "feasible",
        "target_label_cost", "target_unlabeled_cost", "traffic_until_ready",
    )
    for spec in specs:
        scenario = spec["name"]
        summaries[scenario] = {"scenario": spec, "methods": {}, "paired_vs_stale": {}}
        for method in METHODS:
            summaries[scenario]["methods"][method] = {}
            for metric in metrics:
                summaries[scenario]["methods"][method][metric] = hierarchical_summary(
                    collect_arrays(rows, scenario, method, metric),
                    seed=1_000_000 + counter,
                    replicates=BOOTSTRAP_REPLICATES,
                )
                counter += 1
            if method != "stale":
                summaries[scenario]["paired_vs_stale"][method] = {}
                for metric in ("coverage", "precision_shortfall"):
                    summaries[scenario]["paired_vs_stale"][method][metric] = hierarchical_summary(
                        paired_arrays(rows, scenario, method, "stale", metric),
                        seed=2_000_000 + counter,
                        replicates=BOOTSTRAP_REPLICATES,
                    )
                    counter += 1
        monitor_arrays = {
            "detected_by_2000": [], "detection_labels_capped": [],
            "detection_traffic_capped": [],
        }
        for row in rows:
            per_model = {key: [] for key in monitor_arrays}
            for resplit in row["resplits"]:
                monitor = resplit["scenarios"][scenario]["methods"][
                    "expiration_then_recertification"
                ]["monitor"]
                for key in per_model:
                    per_model[key].append(float(monitor[key]))
            for key in monitor_arrays:
                monitor_arrays[key].append(per_model[key])
        summaries[scenario]["monitor"] = {
            key: hierarchical_summary(
                values, seed=3_000_000 + counter + offset,
                replicates=BOOTSTRAP_REPLICATES,
            )
            for offset, (key, values) in enumerate(monitor_arrays.items())
        }
        counter += len(monitor_arrays)
    payload = {
        "schema_version": 1,
        "experiment": "iclr2027_controlled_distribution_shift_aggregate",
        "independent_model_count": len(MODEL_SEEDS),
        "nested_resplits_per_model": len(RESPLIT_SEEDS),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "raw_artifact_sha256": {path.name: sha256_file(path) for path in paths},
        "git": git_state(),
        "runner_sha256": sha256_file(Path(__file__)),
        "scenarios": summaries,
    }
    root.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")
    with csv_output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "model_seed", "resplit_seed", "scenario", "shift_type",
            "oos_prevalence", "severity", "method", "coverage",
            "realized_precision", "precision_shortfall", "feasible",
            "target_label_cost", "target_unlabeled_cost", "traffic_until_ready",
            "detected_by_2000", "detection_labels_capped",
        ])
        for row in rows:
            for resplit in row["resplits"]:
                for spec in specs:
                    scenario = resplit["scenarios"][spec["name"]]
                    for method, result in scenario["methods"].items():
                        monitor = result.get("monitor", {})
                        writer.writerow([
                            row["model_seed"], resplit["resplit_seed"], spec["name"],
                            spec["shift_type"], spec["oos_prevalence"], spec["severity"],
                            method, result["coverage"], result["realized_precision"],
                            result["precision_shortfall"], result["feasible"],
                            result["target_label_cost"], result["target_unlabeled_cost"],
                            result["traffic_until_ready"],
                            monitor.get("detected_by_2000"),
                            monitor.get("detection_labels_capped"),
                        ])
    print(f"wrote {output}")
    print(f"wrote {csv_output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model-seed", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        if args.model_seed is not None:
            raise ValueError("aggregate cannot be combined with model seed")
        aggregate(args.root, args.force)
    else:
        if args.model_seed is None:
            raise ValueError("model seed is required")
        run_model(args.root, args.model_seed, args.force)


if __name__ == "__main__":
    main()
