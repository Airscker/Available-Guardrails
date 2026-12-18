import numpy as np
import pytest

from bandit_tool.boundary import planning_diagnostics as diagnostic


def test_projected_tables_match_production_on_identical_inputs():
    rng = np.random.default_rng(17)
    counts = rng.integers(0, 4, size=(4, 2, 20))
    p, c, s = diagnostic.base._counts_to_rows(counts)
    order = diagnostic.power.reliability_order(p, c, s, np.arange(len(p)), np.arange(4))
    expected = diagnostic.power.plugin_segment_tables(
        p, c, s, np.arange(len(p)), order, 200, .9, .1, 2, diagnostic.gen.GRID)
    actual = diagnostic.tables(counts, order, 200, .9, .1, 2, False)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_integrated_table_uses_all_random_support_counts():
    counts = np.zeros((2, 2, 20), dtype=int)
    counts[:, 0, 10] = (15, 5)
    table = diagnostic.tables(counts, np.array([0, 1]), 58, .9, .05, 1, True)
    expected = diagnostic.power.integrated_start_coverage(58, .75, .5/16, .9, .05)
    assert table[0][0, 0] == pytest.approx(expected, abs=1e-13)
    assert table[1][0, 0] == 0.


def test_regret_bound_holds_for_random_finite_candidate_pools():
    rng = np.random.default_rng(12)
    for _ in range(1000):
        start = rng.random(8)
        deployed = start + (1 - start) * rng.random(8)
        estimated = rng.random(8)
        regret, bound = diagnostic.score_error_bound(estimated, start, deployed)
        assert regret <= bound + 1e-12


def test_regret_bound_rejects_incompatible_policies():
    with pytest.raises(ValueError):
        diagnostic.score_error_bound([.2], [.8], [.4])


def test_exact_start_scores_do_not_remove_sequence_regret():
    regret, bound = diagnostic.score_error_bound([.6, .5], [.6, .5], [.6, .9])
    assert regret == pytest.approx(.3)
    assert bound == pytest.approx(.4)
