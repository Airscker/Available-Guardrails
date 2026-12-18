"""Independent synthetic scaling study for support and guarantee granularity."""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import platform
import subprocess
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import beta, binom
from bandit_tool import paths


DEFAULT_OUTPUT_ROOT = paths.RESULTS / "granularity_scaling"
N_VALUES = (500, 1_000, 2_000, 5_000, 10_000, 20_000)
K_VALUES = (10, 50, 100, 500)
TRAFFIC_VALUES = ("balanced", "zipf")
HETEROGENEITY_VALUES = ("homogeneous", "heterogeneous")
TAU_VALUES = (0.8, 0.9, 0.95)
DELTA_VALUES = (0.01, 0.05, 0.1)
SCORE_VALUES = ("oracle", "strong", "weak", "uninformative")
METHODS = (
    "global_simultaneous",
    "fixed_five_simultaneous",
    "support_adaptive_simultaneous",
    "per_class_marginal",
    "per_class_simultaneous",
)
GRID = np.linspace(0.0, 0.95, 20)
QUALITY_BETA = {
    "oracle": ((20.0, 1.0), (1.0, 20.0)),
    "strong": ((5.0, 2.0), (2.0, 5.0)),
    "weak": ((3.0, 2.5), (2.5, 3.0)),
    "uninformative": ((1.0, 1.0), (1.0, 1.0)),
}
PLAN_FRACTION = 0.2
BASE_SEED = 20270820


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


def _write_json_gzip(path, payload):
    encoded = (json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n").encode()
    with Path(path).open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0
        ) as compressed:
            compressed.write(encoded)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cell_key(cell):
    return "__".join(str(cell[key]) for key in (
        "n", "K", "traffic", "heterogeneity", "tau", "delta", "score"
    ))


def _cell_hash(cell):
    return int(hashlib.sha256(_cell_key(cell).encode()).hexdigest(), 16)


def all_cells():
    keys = ("n", "K", "traffic", "heterogeneity", "tau", "delta", "score")
    values = (
        N_VALUES, K_VALUES, TRAFFIC_VALUES, HETEROGENEITY_VALUES,
        TAU_VALUES, DELTA_VALUES, SCORE_VALUES,
    )
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]


def selected_cells(mode):
    if mode == "pilot":
        cells = [cell for cell in all_cells() if _cell_hash(cell) % 64 == 1]
    elif mode == "confirm":
        cells = [cell for cell in all_cells() if _cell_hash(cell) % 16 == 0]
    else:
        raise ValueError("mode must be pilot or confirm")
    return sorted(cells, key=_cell_key)


def is_heldout_cell(cell):
    digest = hashlib.sha256(("heldout::" + _cell_key(cell)).encode()).digest()
    return digest[0] % 5 == 0


def _traffic_and_error(cell):
    K = cell["K"]
    rng = np.random.default_rng(_cell_hash(cell) % (2**32))
    if cell["traffic"] == "balanced":
        traffic = np.full(K, 1.0 / K)
    else:
        traffic = np.arange(1, K + 1, dtype=float) ** -1.2
        traffic /= traffic.sum()
        traffic = traffic[rng.permutation(K)]
    if cell["heterogeneity"] == "homogeneous":
        error = np.full(K, 0.20)
    else:
        error = np.linspace(0.08, 0.35, K)
        error = error[rng.permutation(K)]
    return traffic, error


def _population_probabilities(cell):
    traffic, error = _traffic_and_error(cell)
    correct_beta, error_beta = QUALITY_BETA[cell["score"]]
    edges = np.linspace(0.0, 1.0, len(GRID) + 1)
    correct_bins = np.diff(beta.cdf(edges, *correct_beta))
    error_bins = np.diff(beta.cdf(edges, *error_beta))
    probabilities = np.empty((cell["K"], 2, len(GRID)), dtype=float)
    probabilities[:, 0, :] = traffic[:, None] * (1.0 - error[:, None]) * correct_bins
    probabilities[:, 1, :] = traffic[:, None] * error[:, None] * error_bins
    probabilities /= probabilities.sum()
    return probabilities


@lru_cache(maxsize=512)
def _max_passing_errors(n_max, tau, level):
    """Largest e with Binomial(n, 1-tau).cdf(e) <= level for every n."""
    alpha = 1.0 - tau
    n = np.arange(n_max + 1)
    result = np.full(n_max + 1, -1, dtype=int)
    positive = n > 0
    guesses = np.asarray(binom.ppf(level, n[positive], alpha), dtype=int)
    ns = n[positive]
    too_large = binom.cdf(guesses, ns, alpha) > level
    guesses[too_large] -= 1
    result[positive] = guesses
    result.setflags(write=False)
    return result


def _planning_start(counts, tau, level, cert_to_plan_ratio):
    selected = counts.sum(axis=0)
    errors = counts[1]
    total = selected[0]
    cumulative_selected = np.cumsum(selected[::-1])[::-1]
    cumulative_errors = np.cumsum(errors[::-1])[::-1]
    precision = np.divide(
        cumulative_selected - cumulative_errors,
        cumulative_selected,
        out=np.zeros_like(cumulative_selected, dtype=float),
        where=cumulative_selected > 0,
    )
    expected_cert = np.maximum(cumulative_selected * cert_to_plan_ratio, 1e-12)
    slack = np.sqrt(np.log(1.0 / level) / (2.0 * expected_cert))
    passing = np.flatnonzero((cumulative_selected > 0) & (precision - 2 * slack >= tau))
    if len(passing):
        return int(passing[0])
    margin = np.where(cumulative_selected > 0, precision - slack, -np.inf)
    return int(np.argmax(margin)) if np.isfinite(margin).any() else None


def _certify_unit(plan_counts, cert_counts, tau, level, ratio):
    start = _planning_start(plan_counts, tau, level, ratio)
    if start is None:
        return None
    selected = np.cumsum(cert_counts.sum(axis=0)[::-1])[::-1]
    errors = np.cumsum(cert_counts[1][::-1])[::-1]
    max_errors = _max_passing_errors(int(selected.max(initial=0)), tau, level)
    certified = None
    tests = 0
    for candidate in range(start, -1, -1):
        tests += 1
        n = int(selected[candidate])
        e = int(errors[candidate])
        if n > 0 and e <= max_errors[n]:
            certified = candidate
        else:
            break
    return {"threshold_index": certified, "tests_attempted": tests}


def _rank_groups(plan_counts):
    total = plan_counts.sum(axis=(1, 2))
    errors = plan_counts[:, 1, :].sum(axis=1)
    error_rate = np.divide(
        errors, total, out=np.ones_like(errors, dtype=float), where=total > 0
    )
    bin_centers = GRID + 0.025
    score_sum = (plan_counts.sum(axis=1) * bin_centers).sum(axis=1)
    mean_score = np.divide(
        score_sum, total, out=np.zeros_like(score_sum), where=total > 0
    )
    return np.lexsort((np.arange(len(total)), -mean_score, error_rate))


def _equal_count_mapping(order, units):
    mapping = np.empty(len(order), dtype=int)
    for rank, group in enumerate(order):
        mapping[group] = min(units - 1, rank * units // len(order))
    return mapping


def _balanced_support_mapping(order, support, units):
    mapping = np.empty(len(order), dtype=int)
    total = float(support.sum())
    cumulative = 0.0
    for group in order:
        unit = min(units - 1, int(cumulative * units / max(total, 1.0)))
        mapping[group] = unit
        cumulative += float(support[group])
    # Empty ids can arise after integer sampling; compress without reordering.
    _, inverse = np.unique(mapping, return_inverse=True)
    return inverse.astype(int)


def _zero_error_support(tau, level):
    return int(math.ceil(math.log(level) / math.log(tau)))


def _adaptive_mapping(plan_counts, n_cert, tau, delta):
    support = plan_counts.sum(axis=(1, 2))
    order = _rank_groups(plan_counts)
    K = len(support)
    units = K
    for _ in range(20):
        required = _zero_error_support(tau, delta / units)
        proposed = max(1, min(K, int(0.5 * n_cert / required)))
        if proposed == units:
            break
        units = proposed
    while units > 1:
        mapping = _balanced_support_mapping(order, support, units)
        actual_units = int(mapping.max()) + 1
        required = _zero_error_support(tau, delta / actual_units)
        planned = np.bincount(mapping, weights=support, minlength=actual_units)
        expected_selected_cert = planned * ((1.0 - PLAN_FRACTION) / PLAN_FRACTION) * 0.5
        if expected_selected_cert.min(initial=np.inf) >= required:
            return mapping, required
        units -= 1
    return np.zeros(K, dtype=int), _zero_error_support(tau, delta)


def _aggregate_counts(counts, mapping):
    units = int(mapping.max()) + 1
    aggregated = np.zeros((units, 2, counts.shape[2]), dtype=int)
    np.add.at(aggregated, mapping, counts)
    return aggregated


def _method_mapping(method, plan_counts, cell, n_cert):
    K = cell["K"]
    order = _rank_groups(plan_counts)
    if method == "global_simultaneous":
        return np.zeros(K, dtype=int), None
    if method == "fixed_five_simultaneous":
        return _equal_count_mapping(order, min(5, K)), None
    if method == "support_adaptive_simultaneous":
        return _adaptive_mapping(plan_counts, n_cert, cell["tau"], cell["delta"])
    return np.arange(K, dtype=int), None


def _run_method(method, plan_counts, cert_counts, probabilities, cell):
    n_plan = int(round(PLAN_FRACTION * cell["n"]))
    n_cert = cell["n"] - n_plan
    mapping, adaptive_required = _method_mapping(method, plan_counts, cell, n_cert)
    plan_units = _aggregate_counts(plan_counts, mapping)
    cert_units = _aggregate_counts(cert_counts, mapping)
    probability_units = np.zeros((plan_units.shape[0], 2, probabilities.shape[2]))
    np.add.at(probability_units, mapping, probabilities)
    unit_count = len(plan_units)
    level = (
        cell["delta"]
        if method == "per_class_marginal"
        else cell["delta"] / unit_count
    )
    ratio = n_cert / n_plan
    certificates = []
    for unit in range(unit_count):
        certificates.append(_certify_unit(
            plan_units[unit], cert_units[unit], cell["tau"], level, ratio
        ))
    coverage = 0.0
    certified_traffic = 0.0
    precisions = []
    certified_units = 0
    false_units = 0
    for unit, certificate in enumerate(certificates):
        if certificate is None or certificate["threshold_index"] is None:
            continue
        certified_units += 1
        threshold = certificate["threshold_index"]
        selected_mass = float(probability_units[unit, :, threshold:].sum())
        error_mass = float(probability_units[unit, 1, threshold:].sum())
        traffic_mass = float(probability_units[unit].sum())
        precision = 1.0 - error_mass / selected_mass if selected_mass else 1.0
        coverage += selected_mass
        certified_traffic += traffic_mass
        precisions.append(precision)
        false_units += precision + 1e-12 < cell["tau"]
    simultaneous = method != "per_class_marginal"
    return {
        "coverage": coverage,
        "certified": certified_units > 0,
        "certified_units": certified_units,
        "total_units": unit_count,
        "granularity_fraction": unit_count / cell["K"],
        "certified_traffic_share": certified_traffic,
        "worst_population_precision": min(precisions) if precisions else None,
        "false_certification": false_units > 0 if simultaneous else None,
        "false_certified_units": false_units,
        "adaptive_required_zero_error_support": adaptive_required,
    }


def run_trial(cell, trial, probabilities):
    seed = (BASE_SEED + _cell_hash(cell) + 1_000_003 * trial) % (2**63 - 1)
    rng = np.random.default_rng(seed)
    n_plan = int(round(PLAN_FRACTION * cell["n"]))
    n_cert = cell["n"] - n_plan
    plan = rng.multinomial(n_plan, probabilities.ravel()).reshape(probabilities.shape)
    certification = rng.multinomial(n_cert, probabilities.ravel()).reshape(
        probabilities.shape
    )
    return {
        method: _run_method(method, plan, certification, probabilities, cell)
        for method in METHODS
    }


def _exact_interval(events, trials, alpha=0.05):
    lower = 0.0 if events == 0 else float(beta.ppf(alpha / 2, events, trials - events + 1))
    upper = 1.0 if events == trials else float(beta.ppf(1 - alpha / 2, events + 1, trials - events))
    return [lower, upper]


def run_cell(cell, trials, mode):
    probabilities = _population_probabilities(cell)
    rows = [run_trial(cell, trial, probabilities) for trial in range(trials)]
    summaries = {}
    for method in METHODS:
        metrics = {key for row in rows for key in row[method]}
        summaries[method] = {
            metric: [row[method][metric] for row in rows]
            for metric in sorted(metrics)
        }
        false = summaries[method]["false_certification"]
        if any(value is not None for value in false):
            events = sum(bool(value) for value in false)
            summaries[method]["false_certification_summary"] = {
                "events": events,
                "trials": trials,
                "rate": events / trials,
                "clopper_pearson_95": _exact_interval(events, trials),
            }
    return {
        "experiment": "p0_iclr2027_granularity_scaling",
        "mode": mode,
        "cell_id": _cell_key(cell),
        "cell": cell,
        "heldout_support_law_validation": is_heldout_cell(cell),
        "trials": trials,
        "independent_unit": "independent_planning_and_certification_draw_pair",
        "plan_fraction": PLAN_FRACTION,
        "score_grid": GRID.tolist(),
        "methods": summaries,
    }


def _run_cell_task(arguments):
    cell, trials, mode, output = arguments
    payload = run_cell(cell, trials, mode)
    _write_json_gzip(output, payload)
    return str(output)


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


def run(mode, trials, workers, output_root=DEFAULT_OUTPUT_ROOT, force=False):
    output_root = Path(output_root).resolve()
    expected = DEFAULT_OUTPUT_ROOT.resolve()
    if output_root != expected and expected not in output_root.parents:
        raise ValueError(f"output-root must be within {expected}")
    output_dir = output_root / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    cells = selected_cells(mode)
    outputs = [output_dir / f"cell-{index:04d}.json.gz" for index in range(len(cells))]
    if not force:
        existing = [path for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(f"output exists; use --force: {existing[0]}")
    tasks = [(cell, trials, mode, output) for cell, output in zip(cells, outputs)]
    if workers == 1:
        for task in tasks:
            _run_cell_task(task)
    else:
        with get_context("spawn").Pool(workers) as pool:
            list(pool.imap_unordered(_run_cell_task, tasks))
    root = paths.ROOT
    manifest = {
        "experiment": "p0_iclr2027_granularity_scaling_manifest",
        "mode": mode,
        "cell_selection": (
            "sha256(cell)%64==1" if mode == "pilot" else "sha256(cell)%16==0"
        ),
        "cells": len(cells),
        "trials_per_cell": trials,
        "base_seed": BASE_SEED,
        "git": _git_state(root),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "uv_lock_sha256": _sha256(root / "uv.lock"),
        "source_sha256": _sha256(Path(__file__)),
        "artifacts": {path.name: _sha256(path) for path in sorted(outputs)},
    }
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"output exists; use --force: {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(outputs)} {mode} cells under {output_dir}")
    return outputs


def exact_candidate_power(n, true_error, tau, level):
    max_errors = _max_passing_errors(int(n), float(tau), float(level))
    cutoff = int(max_errors[int(n)])
    return 0.0 if cutoff < 0 else float(binom.cdf(cutoff, int(n), true_error))


def run_support_law(trials, output_root=DEFAULT_OUTPUT_ROOT, force=False):
    output_root = Path(output_root).resolve()
    expected = DEFAULT_OUTPUT_ROOT.resolve()
    if output_root != expected and expected not in output_root.parents:
        raise ValueError(f"output-root must be within {expected}")
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "support_law.json.gz"
    if output.exists() and not force:
        raise FileExistsError(f"output exists; use --force: {output}")
    cells = []
    rng = np.random.default_rng(BASE_SEED + 99)
    for tau, delta, units, ratio, n in itertools.product(
        TAU_VALUES, DELTA_VALUES, (1, 5, 50, 500),
        (0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1),
        (10, 20, 50, 100, 200, 500, 1_000, 2_000),
    ):
        alpha = 1.0 - tau
        true_error = min(1.0, ratio * alpha)
        level = delta / units
        predicted = exact_candidate_power(n, true_error, tau, level)
        events = int(rng.binomial(trials, predicted))
        key = f"{tau}|{delta}|{units}|{ratio}|{n}"
        heldout = hashlib.sha256(("support-law::" + key).encode()).digest()[0] % 5 == 0
        cells.append({
            "tau": tau, "delta": delta, "units": units,
            "true_error_ratio": ratio, "true_error": true_error,
            "selected_support": n, "corrected_level": level,
            "predicted_certificate_probability": predicted,
            "observed_certificates": events,
            "trials": trials,
            "observed_certificate_rate": events / trials,
            "heldout": heldout,
        })
    validation = {}
    for split, selected in (
        ("development", [cell for cell in cells if not cell["heldout"]]),
        ("heldout", [cell for cell in cells if cell["heldout"]]),
    ):
        errors = np.asarray([
            cell["observed_certificate_rate"]
            - cell["predicted_certificate_probability"] for cell in selected
        ])
        validation[split] = {
            "cells": len(selected),
            "mean_absolute_error": float(np.abs(errors).mean()),
            "root_mean_squared_error": float(np.sqrt(np.mean(errors**2))),
            "max_absolute_error": float(np.abs(errors).max()),
        }
    required_support = []
    for tau, delta, units, ratio in itertools.product(
        TAU_VALUES, DELTA_VALUES, (1, 5, 50, 500),
        (0.0, 0.25, 0.5, 0.75, 0.9),
    ):
        true_error = ratio * (1.0 - tau)
        n_values = np.arange(1, 20_001)
        cutoffs = _max_passing_errors(20_000, tau, delta / units)[1:]
        power = np.zeros(20_000, dtype=float)
        valid = cutoffs >= 0
        power[valid] = binom.cdf(cutoffs[valid], n_values[valid], true_error)
        for target in (0.8, 0.95):
            passing = np.flatnonzero(power >= target)
            required_support.append({
                "tau": tau, "delta": delta, "units": units,
                "true_error_ratio": ratio, "target_availability": target,
                "required_selected_support": (
                    int(passing[0] + 1) if len(passing) else None
                ),
            })
    root = paths.ROOT
    payload = {
        "experiment": "p0_iclr2027_exact_candidate_support_law",
        "trials_per_cell": trials,
        "independent_unit": "binomial_candidate_certification_draw",
        "git": _git_state(root),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "uv_lock_sha256": _sha256(root / "uv.lock"),
        "source_sha256": _sha256(Path(__file__)),
        "cells": cells,
        "validation": validation,
        "required_support": required_support,
    }
    _write_json_gzip(output, payload)
    print(f"wrote {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "confirm", "support-law"), required=True)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.mode == "support-law":
        run_support_law(arguments.trials or 10_000, arguments.output_root, arguments.force)
    else:
        run(
            arguments.mode,
            arguments.trials or (100 if arguments.mode == "pilot" else 500),
            arguments.workers,
            arguments.output_root,
            arguments.force,
        )
