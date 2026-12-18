"""Contract-matched selective-precision certifiers.

Every certifier controls the same guarantee: with probability at least
``1 - delta`` over the calibration draw, the served rule's marginal (global)
precision is at least ``tau``. They all receive the same frozen score, the same
data-independent candidate grid, the same planning and calibration samples, and
the same ``(tau, delta)``. Only the certification procedure differs, so the
leaderboard isolates certification quality from score quality.

These are faithful reimplementations adapted to a shared interface, not the
original authors' code. Each returns ``threshold=None`` (abstain-all) when no
candidate certifies; no certifier falls back to an uncertified threshold.

Validity notes
--------------
- ``ltt_bonferroni`` / ``ltt_holm``: standard Learn-Then-Test multiple testing
  over a fixed grid. Bonferroni uses corrected Clopper--Pearson bounds. Holm
  orders exact one-sided binomial p-values and applies step-down levels, then
  reports the Clopper--Pearson bound at the level used by the selected test.
- ``coin_hoeffding``: same multiple-testing structure with a Hoeffding bound, a
  distribution-free alternative that isolates the effect of a looser tail bound.
- ``ours_planned_fs``: a fixed test sequence whose start is planned on a
  *disjoint* planning split (independent of the calibration sample), so every
  step is tested at the full level ``delta`` without a multiplicity penalty.
- ``lec_aggregate``: an aggregate (marginal) linear-expectation constraint on
  the mean selected error with an additive Hoeffding slack, chosen over the same
  grid with a Bonferroni correction.
"""

import math
from typing import Callable, Dict, List, Optional, Sequence


BoundFn = Callable[[int, int, float], float]


def hoeffding_upper(errors: int, n: int, delta: float) -> float:
    """Distribution-free upper bound on the selected error rate."""
    if n <= 0:
        return 1.0
    phat = errors / n
    slack = math.sqrt(math.log(1.0 / delta) / (2.0 * n))
    return min(1.0, phat + slack)


def cp_upper(errors: int, n: int, delta: float) -> float:
    """Clopper--Pearson upper confidence bound on the selected error rate."""
    if n <= 0 or errors >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - delta, errors + 1, n - errors))


def exact_binomial_pvalue(errors: int, n: int, null_error_rate: float) -> float:
    """One-sided p-value for testing error rate >= ``null_error_rate``.

    Smaller observed error counts provide evidence against the null. The
    boundary value gives the largest lower-tail probability over the composite
    null, so ``Binomial(n, null_error_rate).cdf(errors)`` is a valid p-value.
    """
    if n <= 0:
        return 1.0
    if not 0.0 <= null_error_rate <= 1.0:
        raise ValueError("null_error_rate must lie in [0, 1]")
    from scipy.stats import binom

    return float(binom.cdf(errors, n, null_error_rate))


def _selected_stats(threshold: float, score: Sequence[float],
                    correct: Sequence[bool]) -> "tuple[int, int]":
    n = 0
    errors = 0
    for value, is_correct in zip(score, correct):
        if value >= threshold:
            n += 1
            errors += 0 if is_correct else 1
    return n, errors


def _result(threshold: Optional[float], score: Sequence[float],
            correct: Sequence[bool], delta: float,
            bound_fn: BoundFn, extra: Optional[Dict] = None) -> Dict:
    if threshold is None:
        payload = {
            "threshold": None,
            "certified": False,
            "no_certificate": True,
            "selected_count": 0,
            "error_count": 0,
            "upper_error_bound": None,
        }
    else:
        n, errors = _selected_stats(threshold, score, correct)
        payload = {
            "threshold": float(threshold),
            "certified": True,
            "no_certificate": False,
            "selected_count": n,
            "error_count": errors,
            "upper_error_bound": float(bound_fn(errors, n, delta)),
        }
    if extra:
        payload.update(extra)
    return payload


def bonferroni_certify(grid: Sequence[float], score: Sequence[float],
                       correct: Sequence[bool], tau: float, delta: float,
                       bound_fn: BoundFn) -> Dict:
    """Test every grid threshold at ``delta / |grid|``; keep the most recall."""
    alpha = 1.0 - tau
    level = delta / max(len(grid), 1)
    best: Optional[float] = None
    best_count = -1
    for threshold in grid:
        n, errors = _selected_stats(threshold, score, correct)
        if n > 0 and bound_fn(errors, n, delta=level) <= alpha and n > best_count:
            best = threshold
            best_count = n
    return _result(best, score, correct, level, bound_fn,
                   {"corrected_level": level, "grid_size": len(grid)})


def holm_certify(grid: Sequence[float], score: Sequence[float],
                 correct: Sequence[bool], tau: float, delta: float,
                 bound_fn: BoundFn) -> Dict:
    """Holm step-down over the grid; keep the most recall among passers.

    The null for each threshold is that its selective error rate is at least
    ``1 - tau``. Hypotheses are ordered by exact one-sided binomial p-values,
    and the k-th ordered hypothesis is tested at ``delta / (m - k)``. A
    threshold is certified only if it and every earlier hypothesis pass. The
    supplied bound function is used to report a confidence bound at the actual
    step-down level, not to order the tests.
    """
    m = len(grid)
    scored = []
    null_error_rate = 1.0 - tau
    for threshold in grid:
        n, errors = _selected_stats(threshold, score, correct)
        p_value = exact_binomial_pvalue(errors, n, null_error_rate)
        scored.append((p_value, float(threshold), n, errors))
    scored.sort(key=lambda item: (item[0], -item[1]))

    passing: List["tuple[float, int, float, float]"] = []
    holm_tests = []
    for k, (p_value, threshold, n, errors) in enumerate(scored):
        level = delta / max(m - k, 1)
        passed = n > 0 and p_value <= level
        upper_error_bound = (
            float(bound_fn(errors, n, delta=level)) if n > 0 else 1.0
        )
        holm_tests.append({
            "threshold": threshold,
            "calibration_selected_count": n,
            "calibration_error_count": errors,
            "p_value": p_value,
            "holm_level": level,
            "upper_error_bound": upper_error_bound,
            "passed": bool(passed),
        })
        if passed:
            passing.append((threshold, n, level, p_value))
        else:
            break
    if not passing:
        return _result(None, score, correct, delta, bound_fn,
                       {"grid_size": m, "holm_tests": holm_tests})
    best = max(passing, key=lambda item: item[1])[0]
    selected = next(item for item in passing if item[0] == best)
    selected_level = selected[2]
    return _result(best, score, correct, selected_level, bound_fn,
                   {
                       "grid_size": m,
                       "corrected_level": selected_level,
                       "raw_p_value": selected[3],
                       "holm_tests": holm_tests,
                   })


def _validate_buffer_multiplier(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("buffer_multiplier must be finite and nonnegative")
    return value


def _resolve_buffer_multiplier(
    buffer: Optional[bool], buffer_multiplier: Optional[float]
) -> float:
    if buffer is not None and buffer_multiplier is not None:
        raise TypeError("specify either buffer or buffer_multiplier, not both")
    if buffer is not None:
        if not isinstance(buffer, bool):
            raise TypeError("buffer must be a boolean")
        return 2.0 if buffer else 0.0
    if buffer_multiplier is None:
        return 2.0
    return _validate_buffer_multiplier(buffer_multiplier)


def _plan_start(plan_score: Sequence[float], plan_correct: Sequence[bool],
                tau: float, delta: float, cal_size: int,
                buffer: Optional[bool] = None, *,
                buffer_multiplier: Optional[float] = None) -> Optional[float]:
    """Plan the descending fixed sequence's starting threshold on the planning
    split only (so the calibration test stays valid).

    Mirrors the reference procedure: order planning examples by decreasing score,
    track cumulative precision, and choose the loosest (lowest-score) threshold
    whose planning precision clears ``tau`` by the requested concentration slack
    anticipated at the calibration count it will retain. If none clears the
    requested margin, fall back to the threshold maximizing the single-slack
    margin. Returns ``None`` only when the planning split is empty.
    """
    buffer_multiplier = _resolve_buffer_multiplier(buffer, buffer_multiplier)
    order = sorted(range(len(plan_score)), key=lambda i: -plan_score[i])
    if not order:
        return None
    total = len(order)
    cum_correct = 0
    best_double: Optional[float] = None
    best_single_value = None
    best_single_margin = -float("inf")
    for rank, idx in enumerate(order, start=1):
        cum_correct += 1 if plan_correct[idx] else 0
        prec = cum_correct / rank
        n_exp = max(cal_size * rank / total, 1e-9)
        slack = math.sqrt(math.log(1.0 / delta) / (2.0 * n_exp))
        margin_required = buffer_multiplier * slack
        if prec - margin_required >= tau:
            best_double = plan_score[idx]  # loosest passing survives the loop
        margin = prec - slack
        if margin > best_single_margin:
            best_single_margin = margin
            best_single_value = plan_score[idx]
    return best_double if best_double is not None else best_single_value


def planned_fixed_sequence_certify(plan_score: Sequence[float],
                                   plan_correct: Sequence[bool],
                                   cal_score: Sequence[float],
                                   cal_correct: Sequence[bool],
                                   tau: float, delta: float,
                                   bound_fn: BoundFn,
                                   grid: Optional[Sequence[float]] = None,
                                   step: float = 0.02,
                                   buffer: Optional[bool] = None, *,
                                   buffer_multiplier: Optional[float] = None) -> Dict:
    """Plan a start on A, then test a fixed descending candidate sequence.

    When supplied, ``grid`` is the complete data-independent candidate set.
    The A-planned score is rounded upward to the first grid point, then only
    descending points from that same grid are tested.  With ``grid=None``, the
    legacy arithmetic ``step`` sequence remains available for compatibility.
    """
    buffer_multiplier = _resolve_buffer_multiplier(buffer, buffer_multiplier)
    start = _plan_start(plan_score, plan_correct, tau, delta, len(cal_score),
                        buffer_multiplier=buffer_multiplier)
    if grid is None:
        candidate_grid = None
        grid_start = None
    else:
        candidate_grid = sorted({float(value) for value in grid})
        if not candidate_grid:
            raise ValueError("grid must contain at least one candidate")
        if not all(math.isfinite(value) for value in candidate_grid):
            raise ValueError("grid candidates must be finite")
        grid_start = None if start is None else next(
            (value for value in candidate_grid if value >= start),
            candidate_grid[-1],
        )
    if start is None:
        return _result(None, cal_score, cal_correct, delta, bound_fn,
                       {
                           "buffer_multiplier": buffer_multiplier,
                           "candidate_step": None if candidate_grid is not None else float(step),
                           "candidate_grid": candidate_grid,
                           "candidate_tests": [],
                           "tests_attempted": 0,
                           "first_failure": None,
                           "planned_start": None,
                           "planned_grid_start": None,
                       })

    return fixed_sequence_from_start(
        start, cal_score, cal_correct, tau, delta, bound_fn,
        grid=candidate_grid, step=step,
        extra={
            "buffer_multiplier": buffer_multiplier,
            "planned_start": None if start is None else float(start),
            "planned_grid_start": grid_start,
        },
    )


def fixed_sequence_from_start(
    start: Optional[float],
    cal_score: Sequence[float],
    cal_correct: Sequence[bool],
    tau: float,
    delta: float,
    bound_fn: BoundFn,
    grid: Optional[Sequence[float]] = None,
    step: float = 0.02,
    extra: Optional[Dict] = None,
) -> Dict:
    """Certify a planning-frozen descending sequence from a supplied start.

    The supplied start must be chosen without inspecting ``cal_score`` or
    ``cal_correct``.  Testing stops at the first failure, so every candidate in
    the fixed sequence can be tested at the full supplied level.
    """
    if start is None:
        payload = {
            "candidate_step": None if grid is not None else float(step),
            "candidate_grid": None if grid is None else list(grid),
            "candidate_tests": [],
            "tests_attempted": 0,
            "first_failure": None,
            "planned_start": None,
            "planned_grid_start": None,
        }
        if extra:
            payload.update(extra)
        return _result(None, cal_score, cal_correct, delta, bound_fn, payload)
    alpha = 1.0 - tau
    certified: Optional[float] = None
    candidate_tests = []
    candidate_grid = None if grid is None else sorted({float(value) for value in grid})
    if candidate_grid is not None:
        if not candidate_grid or not all(math.isfinite(value) for value in candidate_grid):
            raise ValueError("grid must contain finite candidates")
        grid_start = next(
            (value for value in candidate_grid if value >= float(start)),
            candidate_grid[-1],
        )
        candidates = [value for value in reversed(candidate_grid) if value <= grid_start]
    else:
        grid_start = None
        candidates = None
    candidate = float(start)
    while candidates if candidates is not None else candidate >= 0.0:
        candidate = candidates.pop(0) if candidates is not None else candidate
        n, errors = _selected_stats(candidate, cal_score, cal_correct)
        upper_error_bound = float(bound_fn(errors, n, delta))
        passed = n > 0 and upper_error_bound <= alpha
        candidate_tests.append(
            {
                "threshold": float(candidate),
                "calibration_selected_count": n,
                "calibration_error_count": errors,
                "upper_error_bound": upper_error_bound,
                "passed": bool(passed),
            }
        )
        if passed:
            certified = candidate
            if candidates is None:
                candidate = round(candidate - step, 12)
        else:
            break
    payload = {
        "candidate_step": None if candidate_grid is not None else float(step),
        "candidate_grid": candidate_grid,
        "candidate_tests": candidate_tests,
        "tests_attempted": len(candidate_tests),
        "first_failure": next(
            (test for test in candidate_tests if not test["passed"]), None
        ),
        "planned_start": float(start),
        "planned_grid_start": grid_start,
    }
    if extra:
        payload.update(extra)
    return _result(certified, cal_score, cal_correct, delta, bound_fn, payload)


def single_threshold_certify(plan_score: Sequence[float],
                             plan_correct: Sequence[bool],
                             cal_score: Sequence[float],
                             cal_correct: Sequence[bool],
                             grid: Sequence[float], tau: float, delta: float,
                             bound_fn: BoundFn) -> Dict:
    """Split-conformal single-cutoff calibration (COIN-style).

    Plan one operating cutoff on the disjoint planning split, round it upward to
    the supplied data-independent grid, then test only that threshold on the
    calibration sample at the full level ``delta``. If it fails, abstain. This
    keeps the candidate family matched to the grid-based certifiers while paying
    no multiplicity penalty and making no attempt to recover recall by descent.
    """
    candidate_grid = sorted({float(value) for value in grid})
    if not candidate_grid:
        raise ValueError("grid must contain at least one candidate")
    if not all(math.isfinite(value) for value in candidate_grid):
        raise ValueError("grid candidates must be finite")
    start = _plan_start(
        plan_score,
        plan_correct,
        tau,
        delta,
        len(cal_score),
        buffer_multiplier=2.0,
    )
    if start is None:
        return _result(None, cal_score, cal_correct, delta, bound_fn,
                       {
                           "planned_start": None,
                           "planned_grid_start": None,
                           "candidate_grid": candidate_grid,
                       })
    grid_start = next(
        (value for value in candidate_grid if value >= start),
        candidate_grid[-1],
    )
    n, errors = _selected_stats(grid_start, cal_score, cal_correct)
    if n > 0 and bound_fn(errors, n, delta) <= 1.0 - tau:
        return _result(grid_start, cal_score, cal_correct, delta, bound_fn,
                       {
                           "planned_start": float(start),
                           "planned_grid_start": grid_start,
                           "candidate_grid": candidate_grid,
                       })
    return _result(None, cal_score, cal_correct, delta, bound_fn,
                   {
                       "planned_start": float(start),
                       "planned_grid_start": grid_start,
                       "candidate_grid": candidate_grid,
                   })


def hoeffding_aggregate_certify(grid: Sequence[float], score: Sequence[float],
                                correct: Sequence[bool], tau: float,
                                delta: float, bound_fn: BoundFn) -> Dict:
    """Aggregate mean-error constraint with an additive Hoeffding slack, selected
    over the grid with a Bonferroni level. A generic distribution-free aggregate
    baseline (not the LEC paper's method, whose code was unavailable at audit)."""
    alpha = 1.0 - tau
    level = delta / max(len(grid), 1)
    best: Optional[float] = None
    best_count = -1
    for threshold in grid:
        n, errors = _selected_stats(threshold, score, correct)
        if n == 0:
            continue
        slack = math.sqrt(math.log(1.0 / level) / (2.0 * n))
        if errors / n + slack <= alpha and n > best_count:
            best = threshold
            best_count = n
    return _result(best, score, correct, level, hoeffding_upper,
                   {"corrected_level": level, "grid_size": len(grid)})


def _adapter_bonferroni(bound_fn: BoundFn):
    def certifier(plan_score, plan_correct, cal_score, cal_correct, grid, tau,
                  delta):
        return bonferroni_certify(grid, cal_score, cal_correct, tau, delta,
                                  bound_fn)

    return certifier


def _adapter_holm(bound_fn: BoundFn):
    def certifier(plan_score, plan_correct, cal_score, cal_correct, grid, tau,
                  delta):
        return holm_certify(grid, cal_score, cal_correct, tau, delta, bound_fn)

    return certifier


def _adapter_ours(plan_score, plan_correct, cal_score, cal_correct, grid, tau,
                  delta):
    return planned_fixed_sequence_certify(
        plan_score, plan_correct, cal_score, cal_correct, tau, delta,
        cp_upper, grid=grid,
    )


def _adapter_ours_nobuffer(plan_score, plan_correct, cal_score, cal_correct,
                           grid, tau, delta):
    return planned_fixed_sequence_certify(
        plan_score, plan_correct, cal_score, cal_correct, tau, delta,
        cp_upper, grid=grid, buffer_multiplier=0.0,
    )


def _adapter_coin_cp(plan_score, plan_correct, cal_score, cal_correct, grid, tau,
                     delta):
    return single_threshold_certify(
        plan_score, plan_correct, cal_score, cal_correct, grid, tau, delta,
        cp_upper,
    )


def _adapter_hoeffding_aggregate(plan_score, plan_correct, cal_score,
                                 cal_correct, grid, tau, delta):
    return hoeffding_aggregate_certify(grid, cal_score, cal_correct, tau, delta,
                                       hoeffding_upper)


CERTIFIERS = {
    "ours_planned_fs": _adapter_ours,
    "ours_planned_fs_nobuffer": _adapter_ours_nobuffer,
    "ltt_bonferroni": _adapter_bonferroni(cp_upper),
    "ltt_holm": _adapter_holm(cp_upper),
    "coin_cp": _adapter_coin_cp,
    "coin_hoeffding": _adapter_bonferroni(hoeffding_upper),
    "hoeffding_aggregate": _adapter_hoeffding_aggregate,
}


CERTIFIER_LANE = {name: "global_marginal" for name in CERTIFIERS}
