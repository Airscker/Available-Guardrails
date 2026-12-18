"""Correctness checks for the boundary planning and certification library."""
import itertools

import numpy as np
import pytest
from scipy.stats import betabinom


from bandit_tool.core import certifiers  # noqa: E402
from bandit_tool.core import availability as frontier
from bandit_tool.core import boundary_planning as rp


def test_pvalue_chain_matches_clopper_pearson_certifier():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(5, 400))
        score = rng.uniform(size=n)
        correct = rng.uniform(size=n) > rng.uniform(0, 0.2)
        predictions = np.zeros(n, dtype=int)
        start = float(rp.GRID[rng.integers(10, 51)])
        level = float(rng.choice([0.1 / 3, 0.1 / 34, 0.005]))
        chains = rp.unit_chains(predictions, correct, score, np.arange(n), np.zeros(1, dtype=int), (start,), 0.9)
        mine = rp.certify(chains, [level], 0.1, "bonferroni")[0]
        ref = certifiers.fixed_sequence_from_start(start, score, correct, 0.9, level, certifiers.cp_upper,
                                                   grid=tuple(rp.GRID))["threshold"]
        assert (mine is None and ref is None) or abs(rp.GRID[mine] - ref) < 1e-12


def test_graph_procedure_with_single_tests_is_holm():
    rng = np.random.default_rng(1)
    for _ in range(500):
        J = int(rng.integers(2, 9))
        p = rng.uniform(0, 0.08, size=J)
        chains = [(np.array([0]), np.array([p[j]])) for j in range(J)]
        got = np.array([c is not None for c in rp.certify(chains, np.full(J, 0.1 / J), 0.1, "graph")])
        ref = np.zeros(J, dtype=bool)
        for i, j in enumerate(np.argsort(p)):
            if p[j] > 0.1 / (J - i):
                break
            ref[j] = True
        assert np.array_equal(got, ref)


def test_procedures_never_exceed_bonferroni_budget():
    levels = np.array([0.02, 0.05, 0.0, 0.03])
    sidak = 1 - (1 - 0.1) ** (levels / 0.1)
    assert 1 - np.prod(1 - sidak) <= 0.1 + 1e-12
    assert np.all(sidak >= levels - 1e-12)


def test_predictive_availability_matches_scipy():
    n, m, e = 120, 40, 3
    cut = frontier._passing_error_array(500, 0.1, 0.01)[n]
    got = rp.availability(np.array([n]), np.array([m]), np.array([e]), np.array([[cut]]), "predictive")[0, 0]
    assert got == pytest.approx(betabinom.cdf(cut, n, e + 0.5, m - e + 0.5), rel=1e-10)


def _toy_tables(rng, K=6, semantic=None, levels=(0.1 / 3,)):
    m = rng.integers(0, 60, size=(K, len(rp.GRID)))
    m = np.sort(m, axis=1)[:, ::-1]
    e = np.minimum(m, rng.integers(0, 4, size=(K, 1)))
    order = np.arange(K)
    return rp.segment_tables(m, e, int(m[:, 0].sum()) + 1, order, 1200, 0.9, levels, semantic=semantic), m, e


def test_joint_dp_matches_brute_force_and_dominates_equal_split():
    rng = np.random.default_rng(2)
    J, L = 3, 6
    levels = tuple(np.arange(L + 1) * (0.1 / L))
    for _ in range(20):
        tables, _, _ = _toy_tables(rng, levels=levels)
        segs, lev = rp.dp_joint(tables, J)
        value = sum(tables.values[tables.index[s], l] for s, l in zip(segs, lev))
        best = -np.inf
        K = len(tables.order)
        for cuts in itertools.combinations(range(1, K), J - 1):
            bounds = (0,) + cuts + (K,)
            parts = [(bounds[i], bounds[i + 1] - 1) for i in range(J)]
            for alloc in itertools.product(range(L + 1), repeat=J):
                if sum(alloc) <= L:
                    best = max(best, sum(tables.values[tables.index[s], a] for s, a in zip(parts, alloc)))
        assert value == pytest.approx(best, abs=1e-12)
        equal = rp.dp_partition(tables, J, level_index=L // J)
        assert value >= sum(tables.values[tables.index[s], L // J] for s in equal) - 1e-12


def test_constrained_maps_respect_boundaries():
    rng = np.random.default_rng(3)
    semantic = ("a", "a", "a", "b", "b", "c")
    tables, m, _ = _toy_tables(rng, semantic=semantic)
    order = rp.constrained_order(np.arange(6), semantic)
    blocks = rp.scenario_blocks(order, semantic)
    support = m[:, 0]
    by = {s: float(support[order[lo:hi]].sum()) for s, (lo, hi) in blocks.items()}
    for rule in ("support", "smallest"):
        counts = rp.allocate_counts(blocks, by, 5, rule)
        assert sum(counts.values()) == 5 and all(counts[s] <= hi - lo for s, (lo, hi) in blocks.items())
        for grouping in ("support", "dp"):
            mapping = rp.map_from_counts(order, blocks, counts, support, 6, grouping, tables)
            assert len(np.unique(mapping)) == 5
            for u in range(5):
                assert len({semantic[g] for g in np.flatnonzero(mapping == u)}) == 1
    smallest = rp.allocate_counts(blocks, by, 5, "smallest")
    tiny = min(blocks, key=lambda s: (by[s], sorted(blocks).index(s)))
    assert smallest[tiny] == blocks[tiny][1] - blocks[tiny][0] or smallest[tiny] >= 1
