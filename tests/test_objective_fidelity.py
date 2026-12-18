import numpy as np
from scipy.stats import binom

from bandit_tool.synthetic import objective_fidelity as module


def test_all_set_partitions_are_unique_and_complete():
    partitions = list(module.set_partitions(list(range(4))))
    canonical = {tuple(sorted(tuple(sorted(s)) for s in p)) for p in partitions}
    assert len(partitions) == len(canonical) == 15
    assert [sum(len(p) == j for p in partitions) for j in range(1, 5)] == [1, 7, 6, 1]


def test_exact_multinomial_matches_independent_integration_and_lower_bound():
    result = module.exact_segment([.3, .01, .2, .09, .4], 20, .7, .1)
    assert result['integration_error'] < 1e-12
    assert np.all(result['deployed'] >= result['integrated']-1e-12)
    assert result['deployed'][1] > result['integrated'][1]


def test_zero_error_counterexample_without_large_multinomial_enumeration():
    actual = module.integrated_start_coverage(58, .5, 0., .9, .05)
    expected = .5*binom.sf(28, 58, .5)
    assert abs(actual-expected) < 1e-14
    assert abs(actual-.2760791965276023) < 1e-14
    assert actual < .5


def test_exact_partition_reference_matches_dp_and_oracle_ordering():
    row = module.run_cell(20, .7, 2, 'skewed')
    assert row['max_dp_error'] < 1e-12
    assert row['starting_surrogate_regret'] >= -1e-12
    assert row['order_regret'] >= -1e-12
