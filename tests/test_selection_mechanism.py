"""Independent replay checks for the paired mechanism evaluator."""
import numpy as np

from bandit_tool.synthetic import selection_mechanism as study
from bandit_tool.synthetic import power_frontier as reference
from bandit_tool.core.availability import integrated_start_coverage


def test_vectorized_sequence_matches_scalar_reference():
    cell = dict(n=800, K=12, traffic="zipf", heterogeneity="heterogeneous",
                score="strong", tau=.9, delta=.1)
    pop = study.gen._population_probabilities(cell)
    rng = np.random.default_rng(4)
    plan = rng.multinomial(160, pop.ravel()).reshape(pop.shape)
    cert = rng.multinomial(640, pop.ravel(), size=13).reshape((13,) + pop.shape)
    for mapping, starts in study.candidates(plan, 640, cell, 3, 0):
        coverage, false = study.evaluate_many(mapping, starts, cert, pop, .9, .1)
        scalar = [reference._evaluate(mapping, starts, c, pop, .9, .1) for c in cert]
        np.testing.assert_allclose(coverage, [r["coverage"] for r in scalar], atol=1e-14)
        np.testing.assert_array_equal(false, [r["false_certification"] for r in scalar])


def test_integrated_zero_error_counterexample():
    from scipy.stats import binom
    np.testing.assert_allclose(integrated_start_coverage(58, .5, 0, .9, .05),
                               .5 * binom.sf(28, 58, .5), atol=1e-14)
    assert integrated_start_coverage(58, 0, .1, .9, .05) == 0


def test_selection_ties_use_declared_order():
    assert study.first_best([.2, .2 + 1e-13, .1]) == 0
    assert study.first_best([.9, .1, .2], [1, 2]) == 2
