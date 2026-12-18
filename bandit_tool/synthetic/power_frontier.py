"""Preregistered synthetic confirmation of power-aware reporting frontiers."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom

from bandit_tool.synthetic import granularity_scaling as base
from bandit_tool.core import availability as frontier
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
DEFAULT_OUTPUT_ROOT = paths.RESULTS / "power_frontier_synthetic"
PLAN_DRAWS = 25
CERTIFICATION_DRAWS = 20
RANDOM_GROUPINGS = 5
PLAN_FRACTION = 0.20
BASE_SEED = 20270827
METHODS = (
    "power_plugin",
    "power_oracle",
    "support_balanced",
    "equal_count",
    "random_grouping",
)
METRICS = (
    "coverage",
    "certified",
    "certified_units",
    "certified_traffic_share",
    "worst_population_precision",
    "false_certification",
)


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


def _write(path: Path, payload) -> None:
    encoded = (json.dumps(_jsonable(payload), sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(encoded)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell_key(cell) -> str:
    return base._cell_key(cell)


def selected_cells():
    return sorted(
        [cell for cell in base.all_cells() if base._cell_hash(cell) % 16 == 7],
        key=_cell_key,
    )


def requested_unit_grid(group_count: int) -> tuple[int, ...]:
    return tuple(sorted({
        value for value in (1, 2, 3, 5, 8, 13, 21, 34, group_count)
        if value <= group_count
    }))


def _stable_seed(*parts) -> int:
    encoded = "::".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") % (2**63 - 1)


def _counts_to_rows(counts: np.ndarray):
    predictions, correct, scores = [], [], []
    centers = np.asarray(base.GRID) + 0.025
    for group, error, threshold_index in np.argwhere(counts > 0):
        count = int(counts[group, error, threshold_index])
        predictions.extend([int(group)] * count)
        correct.extend([not bool(error)] * count)
        scores.extend([float(centers[threshold_index])] * count)
    return (
        np.asarray(predictions, dtype=int),
        np.asarray(correct, dtype=bool),
        np.asarray(scores, dtype=float),
    )


def _equal_count_mapping(order: np.ndarray, units: int) -> np.ndarray:
    mapping = np.empty(len(order), dtype=int)
    for rank, group in enumerate(order):
        mapping[group] = min(units - 1, rank * units // len(order))
    return mapping


def _balanced_support_mapping(
    order: np.ndarray, support: np.ndarray, units: int
) -> np.ndarray:
    mapping = np.empty(len(order), dtype=int)
    cumulative = 0.0
    total = float(support.sum())
    for group in order:
        mapping[group] = min(units - 1, int(cumulative * units / max(total, 1.0)))
        cumulative += float(support[group])
    # Integer sampling can leave an id empty. Equal-count fallback preserves J.
    if len(np.unique(mapping)) != units:
        return _equal_count_mapping(order, units)
    return mapping


def _aggregate(values: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    output = np.zeros((int(mapping.max()) + 1,) + values.shape[1:], dtype=values.dtype)
    np.add.at(output, mapping, values)
    return output


def _best_starts(
    plan_counts: np.ndarray,
    mapping: np.ndarray,
    n_cert: int,
    tau: float,
    delta: float,
) -> tuple[float, ...]:
    units = int(mapping.max()) + 1
    aggregated = _aggregate(plan_counts, mapping)
    level = delta / units
    cutoffs = frontier._passing_error_array(n_cert, 1.0 - tau, level)
    starts = []
    for counts in aggregated:
        selected = np.cumsum(counts.sum(axis=0)[::-1])[::-1]
        errors = np.cumsum(counts[1, ::-1])[::-1]
        q = selected / plan_counts.sum()
        projected_n = np.floor(n_cert * q).astype(int)
        r = (errors + 0.5) / (selected + 1.0)
        cutoff = cutoffs[projected_n]
        availability = np.where(
            (projected_n > 0) & (cutoff >= 0),
            binom.cdf(np.maximum(cutoff, 0), projected_n, r),
            0.0,
        )
        objective = q * availability
        best = max(
            range(len(base.GRID)),
            key=lambda index: (objective[index], projected_n[index], -base.GRID[index]),
        )
        starts.append(float(base.GRID[best]))
    return tuple(starts)


def _evaluate(
    mapping: np.ndarray,
    starts: tuple[float, ...],
    certification: np.ndarray,
    probabilities: np.ndarray,
    tau: float,
    delta: float,
):
    cert_units = _aggregate(certification, mapping)
    population_units = _aggregate(probabilities, mapping)
    unit_count = len(cert_units)
    level = delta / unit_count
    coverage = 0.0
    certified_traffic = 0.0
    certified_units = 0
    precisions = []
    false = False
    for unit in range(unit_count):
        start_index = int(np.searchsorted(base.GRID, starts[unit], side="left"))
        selected = np.cumsum(cert_units[unit].sum(axis=0)[::-1])[::-1]
        errors = np.cumsum(cert_units[unit, 1, ::-1])[::-1]
        certified_index = None
        for candidate in range(start_index, -1, -1):
            n = int(selected[candidate])
            e = int(errors[candidate])
            if n > 0 and binom.cdf(e, n, 1.0 - tau) <= level:
                certified_index = candidate
            else:
                break
        if certified_index is None:
            continue
        certified_units += 1
        mass = float(population_units[unit, :, certified_index:].sum())
        error_mass = float(population_units[unit, 1, certified_index:].sum())
        traffic = float(population_units[unit].sum())
        precision = 1.0 - error_mass / mass if mass else 1.0
        coverage += mass
        certified_traffic += traffic
        precisions.append(precision)
        false |= precision + 1e-12 < tau
    return {
        "coverage": coverage,
        "certified": certified_units > 0,
        "certified_units": certified_units,
        "certified_traffic_share": certified_traffic,
        "worst_population_precision": min(precisions) if precisions else None,
        "false_certification": bool(false),
    }


def _plugin_plan(plan_counts, n_cert, cell, requested_units):
    predictions, correct, score = _counts_to_rows(plan_counts)
    planning = np.arange(len(predictions))
    order = frontier.reliability_order(
        predictions, correct, score, planning, groups=np.arange(cell["K"])
    )
    tables = frontier.plugin_segment_tables(
        predictions, correct, score, planning, order, n_cert,
        cell["tau"], cell["delta"], requested_units, base.GRID,
    )
    return frontier.optimize_partition(
        order, *tables, requested_units, cell["K"]
    )


def _oracle_plan(probabilities, n_cert, cell, requested_units):
    traffic = probabilities.sum(axis=(1, 2))
    errors = probabilities[:, 1, :].sum(axis=1)
    mean_score = (
        probabilities.sum(axis=1) * (np.asarray(base.GRID) + 0.025)
    ).sum(axis=1) / traffic
    order = np.lexsort((np.arange(cell["K"]), -mean_score, errors / traffic))
    tables = frontier.oracle_segment_tables(
        probabilities, order, n_cert, cell["tau"], cell["delta"],
        requested_units, base.GRID,
    )
    return frontier.optimize_partition(
        order, *tables, requested_units, cell["K"]
    )


def _plan_record(mapping, starts, projected_coverage=None, projected_units=None):
    payload = {
        "mapping": [int(value) for value in mapping],
        "starts": [float(value) for value in starts],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["sha256"] = hashlib.sha256(encoded).hexdigest()
    payload["projected_coverage"] = projected_coverage
    payload["projected_certified_units"] = projected_units
    return payload


def run_cell(cell, plan_draws=PLAN_DRAWS, certification_draws=CERTIFICATION_DRAWS):
    probabilities = base._population_probabilities(cell)
    n_plan = int(round(PLAN_FRACTION * cell["n"]))
    n_cert = cell["n"] - n_plan
    unit_grid = requested_unit_grid(cell["K"])
    oracle_plans = {}
    for units in unit_grid:
        plan = _oracle_plan(probabilities, n_cert, cell, units)
        oracle_plans[str(units)] = _plan_record(
            plan.mapping, plan.starts, plan.projected_coverage,
            plan.projected_certified_units,
        )
    planning_rows = []
    for plan_draw in range(plan_draws):
        plan_rng = np.random.default_rng(
            _stable_seed(BASE_SEED, _cell_key(cell), "plan", plan_draw)
        )
        plan_counts = plan_rng.multinomial(
            n_plan, probabilities.ravel()
        ).reshape(probabilities.shape)
        order = base._rank_groups(plan_counts)
        support = plan_counts.sum(axis=(1, 2))
        plans = {}
        random_plans = {}
        for units in unit_grid:
            plugin = _plugin_plan(plan_counts, n_cert, cell, units)
            support_mapping = _balanced_support_mapping(order, support, units)
            equal_mapping = _equal_count_mapping(order, units)
            plans[str(units)] = {
                "power_plugin": _plan_record(
                    plugin.mapping, plugin.starts, plugin.projected_coverage,
                    plugin.projected_certified_units,
                ),
                "support_balanced": _plan_record(
                    support_mapping,
                    _best_starts(
                        plan_counts, support_mapping, n_cert,
                        cell["tau"], cell["delta"],
                    ),
                ),
                "equal_count": _plan_record(
                    equal_mapping,
                    _best_starts(
                        plan_counts, equal_mapping, n_cert,
                        cell["tau"], cell["delta"],
                    ),
                ),
            }
            random_plans[str(units)] = []
            for random_index in range(RANDOM_GROUPINGS):
                random_order = np.random.default_rng(_stable_seed(
                    BASE_SEED, _cell_key(cell), plan_draw, units, random_index
                )).permutation(cell["K"])
                mapping = _balanced_support_mapping(random_order, support, units)
                random_plans[str(units)].append(_plan_record(
                    mapping,
                    _best_starts(
                        plan_counts, mapping, n_cert,
                        cell["tau"], cell["delta"],
                    ),
                ))
        outcomes = []
        for certification_draw in range(certification_draws):
            rng = np.random.default_rng(_stable_seed(
                BASE_SEED, _cell_key(cell), "cert", plan_draw, certification_draw
            ))
            certification = rng.multinomial(
                n_cert, probabilities.ravel()
            ).reshape(probabilities.shape)
            by_units = {}
            for units in unit_grid:
                key = str(units)
                by_method = {}
                for method in ("power_plugin", "support_balanced", "equal_count"):
                    planned = plans[key][method]
                    by_method[method] = _evaluate(
                        np.asarray(planned["mapping"]), tuple(planned["starts"]),
                        certification, probabilities, cell["tau"], cell["delta"],
                    )
                oracle = oracle_plans[key]
                by_method["power_oracle"] = _evaluate(
                    np.asarray(oracle["mapping"]), tuple(oracle["starts"]),
                    certification, probabilities, cell["tau"], cell["delta"],
                )
                random_results = [
                    _evaluate(
                        np.asarray(planned["mapping"]), tuple(planned["starts"]),
                        certification, probabilities, cell["tau"], cell["delta"],
                    )
                    for planned in random_plans[key]
                ]
                by_method["random_grouping"] = {
                    metric: float(np.mean([
                        float(row[metric]) for row in random_results
                        if row[metric] is not None
                    ])) if any(row[metric] is not None for row in random_results) else None
                    for metric in METRICS
                }
                by_units[key] = by_method
            outcomes.append({
                "certification_draw": certification_draw,
                "methods": by_units,
            })
        planning_rows.append({
            "plan_draw": plan_draw,
            "plans": plans,
            "random_plans": random_plans,
            "outcomes": outcomes,
        })
    return {
        "experiment": "iclr2027_power_aware_synthetic_frontier",
        "cell": cell,
        "cell_id": _cell_key(cell),
        "independent_unit": "planning_draw",
        "nested_measure": "certification_draw_within_planning_draw",
        "plan_draws": plan_draws,
        "certification_draws_per_plan": certification_draws,
        "random_groupings_per_plan": RANDOM_GROUPINGS,
        "requested_unit_grid": unit_grid,
        "oracle_plans": oracle_plans,
        "planning_rows": planning_rows,
    }


def _task(arguments):
    index, cell, output, plan_draws, certification_draws = arguments
    payload = run_cell(cell, plan_draws, certification_draws)
    _write(output, payload)
    return index, str(output), _sha256(output)


def run(
    output_root=DEFAULT_OUTPUT_ROOT,
    workers=1,
    plan_draws=PLAN_DRAWS,
    certification_draws=CERTIFICATION_DRAWS,
    limit=None,
):
    output_root = Path(output_root).resolve()
    if output_root != DEFAULT_OUTPUT_ROOT.resolve():
        raise ValueError(f"output root must be {DEFAULT_OUTPUT_ROOT.resolve()}")
    cells = selected_cells()
    if limit is not None:
        cells = cells[: int(limit)]
    outputs = [output_root / f"cell-{index:04d}.json.gz" for index in range(len(cells))]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite {existing[0]}")
    tasks = [
        (index, cell, output, plan_draws, certification_draws)
        for index, (cell, output) in enumerate(zip(cells, outputs))
    ]
    if workers == 1:
        results = [_task(task) for task in tasks]
    else:
        with get_context("spawn").Pool(workers) as pool:
            results = list(pool.imap_unordered(_task, tasks))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.splitlines()
    manifest = {
        "experiment": "iclr2027_power_aware_synthetic_frontier_manifest",
        "preregistration": "docs/experiment-logs/2026-08-27-power-aware-frontier-preregistration.md",
        "cell_selection": "sha256(cell_key) mod 16 == 7",
        "full_selected_cell_count": len(selected_cells()),
        "executed_cell_count": len(cells),
        "plan_draws": int(plan_draws),
        "certification_draws_per_plan": int(certification_draws),
        "git": {"commit": commit, "dirty": bool(status), "status": status},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "source_sha256": {
            "runner": _sha256(Path(__file__)),
            "frontier": _sha256(paths.PACKAGE / "core/availability.py"),
            "base": _sha256(paths.PACKAGE / "synthetic/granularity_scaling.py"),
            "uv_lock": _sha256(PROJECT_ROOT / "uv.lock"),
        },
        "artifacts": {
            Path(path).name: digest for _, path, digest in sorted(results)
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cells": len(cells), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--plan-draws", type=int, default=PLAN_DRAWS)
    parser.add_argument("--certification-draws", type=int, default=CERTIFICATION_DRAWS)
    parser.add_argument("--limit", type=int, default=None)
    arguments = parser.parse_args()
    run(
        arguments.output_root, arguments.workers, arguments.plan_draws,
        arguments.certification_draws, arguments.limit,
    )
