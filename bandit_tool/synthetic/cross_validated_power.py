"""Untouched synthetic confirmation of cross-validated power planning."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import binom

from bandit_tool.synthetic import granularity_scaling as base
from bandit_tool.synthetic import power_frontier as parent
from bandit_tool.core import availability as frontier
from bandit_tool import paths


PROJECT_ROOT = paths.ROOT
DEFAULT_OUTPUT_ROOT = paths.RESULTS / "cross_validated_power_synthetic"
METHODS = (
    "power_cross_validated",
    "power_plugin",
    "power_oracle",
    "support_balanced",
    "equal_count",
    "random_grouping",
)
TIE_TOLERANCE = 1e-12


def selected_cells():
    return sorted(
        [cell for cell in base.all_cells() if base._cell_hash(cell) % 16 == 11],
        key=base._cell_key,
    )


def _split_counts(plan_counts, seed):
    flat = np.repeat(np.arange(plan_counts.size), plan_counts.ravel())
    shuffled = np.random.default_rng(seed).permutation(flat)
    construction_count = len(shuffled) // 2
    construction = np.bincount(
        shuffled[:construction_count], minlength=plan_counts.size
    ).reshape(plan_counts.shape)
    selection = plan_counts - construction
    if construction.sum() != construction_count:
        raise RuntimeError("construction split count mismatch")
    return construction, selection


def _score_frozen_plan(selection_counts, mapping, starts, n_cert, cell):
    units = int(mapping.max()) + 1
    aggregated = parent._aggregate(selection_counts, mapping)
    level = cell["delta"] / units
    value = 0.0
    for unit in range(units):
        threshold_index = int(np.searchsorted(base.GRID, starts[unit], side="left"))
        selected = int(aggregated[unit, :, threshold_index:].sum())
        errors = int(aggregated[unit, 1, threshold_index:].sum())
        q = selected / selection_counts.sum()
        projected_n = int(np.floor(n_cert * q))
        r = (errors + 0.5) / (selected + 1.0)
        value += q * frontier.exact_availability(
            projected_n, r, cell["tau"], level
        )
    return float(value)


def _cross_validated_plan(plan_counts, n_cert, cell, units, plan_draw):
    construction, selection = _split_counts(
        plan_counts,
        parent._stable_seed(
            parent.BASE_SEED, base._cell_key(cell), "construction", plan_draw
        ),
    )
    order = base._rank_groups(construction)
    support = construction.sum(axis=(1, 2))
    plugin = parent._plugin_plan(construction, n_cert, cell, units)
    support_mapping = parent._balanced_support_mapping(order, support, units)
    equal_mapping = parent._equal_count_mapping(order, units)
    candidates = [
        (
            "support_balanced",
            support_mapping,
            parent._best_starts(
                construction, support_mapping, n_cert, cell["tau"], cell["delta"]
            ),
        ),
        (
            "equal_count",
            equal_mapping,
            parent._best_starts(
                construction, equal_mapping, n_cert, cell["tau"], cell["delta"]
            ),
        ),
        ("power_plugin", np.asarray(plugin.mapping), plugin.starts),
    ]
    for random_index in range(parent.RANDOM_GROUPINGS):
        random_order = np.random.default_rng(parent._stable_seed(
            parent.BASE_SEED, base._cell_key(cell), "cv-random", plan_draw,
            units, random_index,
        )).permutation(cell["K"])
        mapping = parent._balanced_support_mapping(random_order, support, units)
        candidates.append((
            f"random_grouping_{random_index}",
            mapping,
            parent._best_starts(
                construction, mapping, n_cert, cell["tau"], cell["delta"]
            ),
        ))
    scored = [
        (
            name,
            mapping,
            starts,
            _score_frozen_plan(selection, mapping, starts, n_cert, cell),
        )
        for name, mapping, starts in candidates
    ]
    selected = scored[0]
    for candidate in scored[1:]:
        if candidate[3] > selected[3] + TIE_TOLERANCE:
            selected = candidate
    name, mapping, _, selection_value = selected
    starts = parent._best_starts(
        plan_counts, mapping, n_cert, cell["tau"], cell["delta"]
    )
    return {
        **parent._plan_record(mapping, starts),
        "selected_candidate_family": name,
        "selection_objective": selection_value,
        "candidate_objectives": {
            candidate_name: value for candidate_name, _, _, value in scored
        },
        "construction_count": int(construction.sum()),
        "selection_count": int(selection.sum()),
    }


def run_cell(
    cell,
    plan_draws=parent.PLAN_DRAWS,
    certification_draws=parent.CERTIFICATION_DRAWS,
):
    probabilities = base._population_probabilities(cell)
    n_plan = int(round(parent.PLAN_FRACTION * cell["n"]))
    n_cert = cell["n"] - n_plan
    unit_grid = parent.requested_unit_grid(cell["K"])
    oracle_plans = {}
    for units in unit_grid:
        plan = parent._oracle_plan(probabilities, n_cert, cell, units)
        oracle_plans[str(units)] = parent._plan_record(
            plan.mapping, plan.starts, plan.projected_coverage,
            plan.projected_certified_units,
        )
    planning_rows = []
    for plan_draw in range(plan_draws):
        rng = np.random.default_rng(parent._stable_seed(
            parent.BASE_SEED + 1, base._cell_key(cell), "plan", plan_draw
        ))
        plan_counts = rng.multinomial(
            n_plan, probabilities.ravel()
        ).reshape(probabilities.shape)
        order = base._rank_groups(plan_counts)
        support = plan_counts.sum(axis=(1, 2))
        plans = {}
        random_plans = {}
        for units in unit_grid:
            key = str(units)
            plugin = parent._plugin_plan(plan_counts, n_cert, cell, units)
            support_mapping = parent._balanced_support_mapping(order, support, units)
            equal_mapping = parent._equal_count_mapping(order, units)
            plans[key] = {
                "power_cross_validated": _cross_validated_plan(
                    plan_counts, n_cert, cell, units, plan_draw
                ),
                "power_plugin": parent._plan_record(
                    plugin.mapping, plugin.starts, plugin.projected_coverage,
                    plugin.projected_certified_units,
                ),
                "support_balanced": parent._plan_record(
                    support_mapping,
                    parent._best_starts(
                        plan_counts, support_mapping, n_cert,
                        cell["tau"], cell["delta"],
                    ),
                ),
                "equal_count": parent._plan_record(
                    equal_mapping,
                    parent._best_starts(
                        plan_counts, equal_mapping, n_cert,
                        cell["tau"], cell["delta"],
                    ),
                ),
            }
            random_plans[key] = []
            for random_index in range(parent.RANDOM_GROUPINGS):
                random_order = np.random.default_rng(parent._stable_seed(
                    parent.BASE_SEED + 1, base._cell_key(cell), plan_draw,
                    units, random_index,
                )).permutation(cell["K"])
                mapping = parent._balanced_support_mapping(
                    random_order, support, units
                )
                random_plans[key].append(parent._plan_record(
                    mapping,
                    parent._best_starts(
                        plan_counts, mapping, n_cert,
                        cell["tau"], cell["delta"],
                    ),
                ))
        outcomes = []
        for certification_draw in range(certification_draws):
            rng = np.random.default_rng(parent._stable_seed(
                parent.BASE_SEED + 1, base._cell_key(cell), "cert", plan_draw,
                certification_draw,
            ))
            certification = rng.multinomial(
                n_cert, probabilities.ravel()
            ).reshape(probabilities.shape)
            by_units = {}
            for units in unit_grid:
                key = str(units)
                by_method = {}
                for method in (
                    "power_cross_validated", "power_plugin",
                    "support_balanced", "equal_count",
                ):
                    planned = plans[key][method]
                    by_method[method] = parent._evaluate(
                        np.asarray(planned["mapping"]), tuple(planned["starts"]),
                        certification, probabilities, cell["tau"], cell["delta"],
                    )
                oracle = oracle_plans[key]
                by_method["power_oracle"] = parent._evaluate(
                    np.asarray(oracle["mapping"]), tuple(oracle["starts"]),
                    certification, probabilities, cell["tau"], cell["delta"],
                )
                random_results = [
                    parent._evaluate(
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
                    for metric in parent.METRICS
                }
                by_units[key] = by_method
            outcomes.append({
                "certification_draw": certification_draw, "methods": by_units
            })
        planning_rows.append({
            "plan_draw": plan_draw, "plans": plans,
            "random_plans": random_plans, "outcomes": outcomes,
        })
    return {
        "experiment": "iclr2027_cross_validated_power_synthetic",
        "cell": cell,
        "cell_id": base._cell_key(cell),
        "independent_unit": "planning_draw",
        "nested_measure": "certification_draw_within_planning_draw",
        "plan_draws": plan_draws,
        "certification_draws_per_plan": certification_draws,
        "requested_unit_grid": unit_grid,
        "oracle_plans": oracle_plans,
        "planning_rows": planning_rows,
    }


def _task(arguments):
    index, cell, output, plan_draws, certification_draws = arguments
    payload = run_cell(cell, plan_draws, certification_draws)
    parent._write(output, payload)
    return index, output.name, parent._sha256(output)


def run(
    output_root=DEFAULT_OUTPUT_ROOT,
    workers=1,
    plan_draws=parent.PLAN_DRAWS,
    certification_draws=parent.CERTIFICATION_DRAWS,
    limit=None,
):
    output_root = Path(output_root).resolve()
    if output_root != DEFAULT_OUTPUT_ROOT.resolve():
        raise ValueError(f"output root must be {DEFAULT_OUTPUT_ROOT.resolve()}")
    cells = selected_cells()
    if limit is not None:
        cells = cells[: int(limit)]
    outputs = [output_root / f"cell-{index:04d}.json.gz" for index in range(len(cells))]
    if any(path.exists() for path in outputs):
        raise FileExistsError("refusing to overwrite cross-validated artifacts")
    tasks = [
        (index, cell, output, plan_draws, certification_draws)
        for index, (cell, output) in enumerate(zip(cells, outputs))
    ]
    if workers == 1:
        results = [_task(task) for task in tasks]
    else:
        with get_context("spawn").Pool(workers) as pool:
            results = list(pool.imap_unordered(_task, tasks))
    status = subprocess.run(
        ["git", "status", "--short"], cwd=PROJECT_ROOT, check=False,
        capture_output=True, text=True,
    ).stdout.splitlines()
    manifest = {
        "experiment": "iclr2027_cross_validated_power_synthetic_manifest",
        "preregistration": "docs/experiment-logs/2026-08-27-cross-validated-power-repair-preregistration.md",
        "cell_selection": "sha256(cell_key) mod 16 == 11",
        "full_selected_cell_count": len(selected_cells()),
        "executed_cell_count": len(cells),
        "plan_draws": int(plan_draws),
        "certification_draws_per_plan": int(certification_draws),
        "git": {
            "commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False,
                capture_output=True, text=True,
            ).stdout.strip(),
            "dirty": bool(status), "status": status,
        },
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
        },
        "source_sha256": {
            "runner": parent._sha256(Path(__file__)),
            "parent_runner": parent._sha256(paths.PACKAGE / "synthetic/power_frontier.py"),
            "frontier": parent._sha256(paths.PACKAGE / "core/availability.py"),
            "uv_lock": parent._sha256(PROJECT_ROOT / "uv.lock"),
        },
        "artifacts": {name: digest for _, name, digest in sorted(results)},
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
    parser.add_argument("--plan-draws", type=int, default=parent.PLAN_DRAWS)
    parser.add_argument("--certification-draws", type=int, default=parent.CERTIFICATION_DRAWS)
    parser.add_argument("--limit", type=int, default=None)
    arguments = parser.parse_args()
    run(
        arguments.output_root, arguments.workers, arguments.plan_draws,
        arguments.certification_draws, arguments.limit,
    )
