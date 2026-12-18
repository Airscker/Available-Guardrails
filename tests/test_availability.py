import itertools

import numpy as np
from scipy.stats import binom


from bandit_tool.core import availability as power_frontier
from bandit_tool.core import certifiers


def test_exact_availability_matches_direct_binomial_tail():
    n, r, tau, level = 73, 0.04, 0.9, 0.01
    cutoff = max(
        [e for e in range(n + 1) if binom.cdf(e, n, 1.0 - tau) <= level],
        default=-1,
    )
    expected = 0.0 if cutoff < 0 else binom.cdf(cutoff, n, r)
    assert power_frontier.exact_availability(n, r, tau, level) == expected


def test_dynamic_program_matches_exhaustive_contiguous_partitions():
    order = (0, 1, 2, 3, 4)
    values = np.full((5, 5), -np.inf)
    starts = np.zeros((5, 5))
    powers = np.zeros((5, 5))
    feasible = np.ones((5, 5), dtype=bool)
    for left in range(5):
        for right in range(left, 5):
            values[left, right] = (right - left + 1) ** 2 + 0.1 * left
            starts[left, right] = 0.05 * (left + right)
            powers[left, right] = 0.2 + 0.01 * left
    plan = power_frontier.optimize_partition(
        order, values, starts, powers, feasible, requested_units=3
    )
    exhaustive = []
    for cuts in itertools.combinations(range(1, 5), 2):
        boundaries = (0,) + cuts + (5,)
        segments = tuple(
            (boundaries[index], boundaries[index + 1] - 1)
            for index in range(3)
        )
        objective = sum(values[left, right] for left, right in segments)
        exhaustive.append((objective, segments))
    best_objective = max(value for value, _ in exhaustive)
    assert plan.projected_coverage == best_objective
    assert plan.segments in {
        segments for value, segments in exhaustive if value == best_objective
    }


def test_semantic_constraint_forbids_cross_domain_segment():
    values = np.ones((4, 4))
    starts = np.zeros((4, 4))
    powers = np.ones((4, 4))
    feasible = np.ones((4, 4), dtype=bool)
    semantic = np.asarray(["a", "a", "b", "b"])
    for left in range(4):
        for right in range(left, 4):
            feasible[left, right] = np.all(semantic[left : right + 1] == semantic[left])
    plan = power_frontier.optimize_partition(
        (0, 1, 2, 3), values, starts, powers, feasible, requested_units=2
    )
    assert plan.segments == ((0, 1), (2, 3))
    try:
        power_frontier.optimize_partition(
            (0, 1, 2, 3), values, starts, powers, feasible, requested_units=1
        )
    except ValueError as error:
        assert "no feasible partition" in str(error)
    else:
        raise AssertionError("a cross-domain single segment must be infeasible")


def test_plugin_objective_uses_error_margin_not_support_alone():
    predictions = np.repeat(np.arange(3), 40)
    correct = np.ones(120, dtype=bool)
    # Equal support, but the middle group is much less reliable.  Only a high
    # threshold removes its errors.
    correct[40:60] = False
    score = np.full(120, 0.8)
    score[40:60] = 0.2
    planning = np.arange(120)
    plan = power_frontier.plugin_frontier_plan(
        predictions, correct, score, planning,
        certification_size=480, tau=0.9, delta=0.1,
        requested_units=2, grid=(0.0, 0.5), order=(0, 1, 2),
    )
    assert 0.5 in plan.starts
    assert plan.projected_coverage > 0


def test_fixed_sequence_from_supplied_start_uses_frozen_grid():
    result = certifiers.fixed_sequence_from_start(
        0.5,
        cal_score=[0.95] * 80 + [0.2] * 20,
        cal_correct=[True] * 100,
        tau=0.9,
        delta=0.1,
        bound_fn=certifiers.cp_upper,
        grid=(0.0, 0.5, 1.0),
    )
    assert result["planned_grid_start"] == 0.5
    assert [row["threshold"] for row in result["candidate_tests"]] == [0.5, 0.0]
    assert result["threshold"] == 0.0
