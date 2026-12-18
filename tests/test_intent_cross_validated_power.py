from types import SimpleNamespace

import numpy as np

from bandit_tool.intent import cross_validated_power as real
from bandit_tool.core import availability as frontier


def test_planning_split_is_deterministic_disjoint_and_complete():
    planning = np.arange(101)
    construction, selection = real._split_planning(planning, "frozen", 7)
    repeat_construction, repeat_selection = real._split_planning(
        planning, "frozen", 7
    )
    assert len(construction) == 50
    assert len(selection) == 51
    assert set(construction).isdisjoint(selection)
    assert set(construction) | set(selection) == set(planning)
    np.testing.assert_array_equal(construction, repeat_construction)
    np.testing.assert_array_equal(selection, repeat_selection)


def test_frozen_plan_score_matches_declared_exact_objective():
    dataset = SimpleNamespace(
        predictions=np.asarray([0, 0, 0, 0]),
        labels=np.asarray([0, 0, 1, 0]),
    )
    selection = np.asarray([0, 1, 2, 3])
    score = np.asarray([0.9, 0.8, 0.4, 0.2])
    mapping = np.asarray([0])
    starts = (0.5,)
    certification_size = 100

    observed = real._score_frozen_plan(
        dataset, selection, score, mapping, starts, certification_size
    )
    selected_share = 0.5
    projected_support = 50
    jeffreys_error = 0.5 / 3.0
    expected = selected_share * frontier.exact_availability(
        projected_support, jeffreys_error, real.base.TAU, real.base.DELTA
    )
    assert observed == expected


def test_different_seed_parts_change_the_construction_split():
    planning = np.arange(200)
    first, _ = real._split_planning(planning, "seed", 1)
    second, _ = real._split_planning(planning, "seed", 2)
    assert not np.array_equal(first, second)
