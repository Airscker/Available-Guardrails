import numpy as np

from bandit_tool.boundary.constrained_replay import constrained_map


def test_semantic_baselines_preserve_every_boundary_and_unit_count():
    semantic = np.array(["a", "a", "a", "b", "b", "c"])
    support = np.array([100, 0, 1, 50, 2, 0])
    for order in (np.arange(6), np.array([5, 3, 0, 4, 2, 1])):
        for equal in (False, True):
            for units in (3, 4, 5, 6):
                m = constrained_map(order, support, semantic, units, equal)
                assert len(np.unique(m)) == units
                assert all(len(set(semantic[m == u])) == 1 for u in range(units))
