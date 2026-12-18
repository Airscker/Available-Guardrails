import importlib
"""Tests for the independent granularity scaling study."""

import importlib.util

import numpy as np


def load_module():
    return importlib.import_module("bandit_tool.synthetic.granularity_scaling")


def test_pilot_and_confirmation_cells_are_disjoint_and_cover_levels():
    module = load_module()
    pilot = module.selected_cells("pilot")
    confirm = module.selected_cells("confirm")
    assert {_cell_tuple(cell) for cell in pilot}.isdisjoint(
        {_cell_tuple(cell) for cell in confirm}
    )
    for cells in (pilot, confirm):
        assert {cell["n"] for cell in cells} == set(module.N_VALUES)
        assert {cell["K"] for cell in cells} == set(module.K_VALUES)
        assert {cell["score"] for cell in cells} == set(module.SCORE_VALUES)


def _cell_tuple(cell):
    return tuple(sorted(cell.items()))


def test_exact_candidate_power_matches_boundary_test_rule():
    module = load_module()
    n, tau, level = 100, 0.9, 0.05
    cutoff = module._max_passing_errors(n, tau, level)[n]
    expected = 0.0 if cutoff < 0 else module.binom.cdf(cutoff, n, 0.08)
    assert module.exact_candidate_power(n, 0.08, tau, level) == expected


def test_adaptive_partition_is_preplanned_and_complete():
    module = load_module()
    counts = np.zeros((10, 2, len(module.GRID)), dtype=int)
    counts[:, 0, -3:] = 5
    mapping, required = module._adaptive_mapping(
        counts, n_cert=800, tau=0.9, delta=0.1
    )
    assert mapping.shape == (10,)
    assert set(mapping) == set(range(mapping.max() + 1))
    assert required > 0


def test_tiny_cell_runs_independent_methods():
    module = load_module()
    cell = {
        "n": 200, "K": 10, "traffic": "balanced",
        "heterogeneity": "homogeneous", "tau": 0.8, "delta": 0.1,
        "score": "strong",
    }
    payload = module.run_cell(cell, trials=3, mode="test")
    assert set(payload["methods"]) == set(module.METHODS)
    assert all(len(values["coverage"]) == 3 for values in payload["methods"].values())
    assert payload["independent_unit"].startswith("independent_")

