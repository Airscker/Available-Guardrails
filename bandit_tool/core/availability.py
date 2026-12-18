"""Planning-only optimization of exact certificate-availability frontiers.

The optimizer in this module never inspects certification outcomes.  For a
declared number of reporting units, it scores every contiguous segment of a
frozen class order by projected selected traffic times the exact binomial
power of its planned starting threshold.  Dynamic programming then finds the
best partition for that order and additive objective.

The resulting plan can be wrong because planning estimates can be noisy.  That
affects availability, not the validity of the later independent certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class FrontierPlan:
    """One optimal matched-granularity plan for a frozen class order."""

    requested_units: int
    order: tuple[int, ...]
    mapping: tuple[int, ...]
    starts: tuple[float, ...]
    projected_coverage: float
    projected_certified_units: float
    segments: tuple[tuple[int, int], ...]


@lru_cache(maxsize=65_536)
def max_passing_errors(n: int, alpha: float, level: float) -> int:
    """Largest error count rejected by the exact one-sided binomial test."""
    n = int(n)
    alpha = float(alpha)
    level = float(level)
    if n <= 0:
        return -1
    if not 0.0 < alpha < 1.0 or not 0.0 < level < 1.0:
        raise ValueError("alpha and level must lie strictly between zero and one")
    guess = int(binom.ppf(level, n, alpha))
    while guess >= 0 and binom.cdf(guess, n, alpha) > level:
        guess -= 1
    while guess + 1 <= n and binom.cdf(guess + 1, n, alpha) <= level:
        guess += 1
    return guess


def exact_availability(
    selected_support: int,
    true_error: float,
    tau: float,
    level: float,
) -> float:
    """Exact probability that one frozen candidate receives a certificate."""
    selected_support = int(selected_support)
    true_error = float(true_error)
    if selected_support <= 0:
        return 0.0
    if not 0.0 <= true_error <= 1.0:
        raise ValueError("true_error must lie in [0, 1]")
    cutoff = max_passing_errors(selected_support, 1.0 - float(tau), float(level))
    return 0.0 if cutoff < 0 else float(binom.cdf(cutoff, selected_support, true_error))


def integrated_start_coverage(
    certification_size: int, traffic: float, true_error: float,
    tau: float, level: float,
) -> float:
    """Expected population coverage of one frozen starting candidate.

    Integrates random IID selected support rather than projecting its mean.
    This is a population quantity, not a confidence bound for estimated inputs.
    """
    n = int(certification_size)
    q, r = float(traffic), float(true_error)
    if n < 0 or n != certification_size or not 0 <= q <= 1 or not 0 <= r <= 1:
        raise ValueError("require integer N >= 0 and q,r in [0,1]")
    if not 0 < tau < 1 or not 0 < level < 1:
        raise ValueError("tau and level must lie in (0,1)")
    if n == 0 or q == 0:
        return 0.0
    counts = np.arange(n + 1)
    cutoffs = _passing_error_array(n, 1 - tau, level)
    powers = binom.cdf(cutoffs, counts, r)
    return float(q * np.dot(binom.pmf(counts, n, q), powers))


@lru_cache(maxsize=2_048)
def _passing_error_array(n_max: int, alpha: float, level: float) -> np.ndarray:
    """Vector of exact rejection cutoffs for supports zero through ``n_max``."""
    n_max = int(n_max)
    ns = np.arange(n_max + 1)
    result = np.full(n_max + 1, -1, dtype=int)
    if n_max:
        guesses = np.asarray(binom.ppf(level, ns[1:], alpha), dtype=int)
        too_large = binom.cdf(guesses, ns[1:], alpha) > level
        guesses[too_large] -= 1
        can_grow = guesses + 1 <= ns[1:]
        grow = can_grow & (binom.cdf(guesses + 1, ns[1:], alpha) <= level)
        guesses[grow] += 1
        result[1:] = guesses
    result.setflags(write=False)
    return result


def reliability_order(
    predictions: np.ndarray,
    correct: np.ndarray,
    score: np.ndarray,
    planning: np.ndarray,
    groups: Sequence[int] | None = None,
) -> np.ndarray:
    """Order predicted classes by planning error, score, then identifier."""
    predictions = np.asarray(predictions)
    correct = np.asarray(correct, dtype=bool)
    score = np.asarray(score, dtype=float)
    planning = np.asarray(planning, dtype=int)
    if groups is None:
        groups = sorted(int(value) for value in np.unique(predictions))
    groups = np.asarray(groups, dtype=int)
    support = np.asarray([
        np.sum(predictions[planning] == group) for group in groups
    ], dtype=float)
    errors = np.asarray([
        np.sum((predictions[planning] == group) & ~correct[planning])
        for group in groups
    ], dtype=float)
    score_sum = np.asarray([
        score[planning][predictions[planning] == group].sum() for group in groups
    ], dtype=float)
    error_rate = np.divide(
        errors, support, out=np.ones_like(errors), where=support > 0
    )
    mean_score = np.divide(
        score_sum, support, out=np.zeros_like(score_sum), where=support > 0
    )
    return groups[np.lexsort((groups, -mean_score, error_rate))]


def _group_threshold_counts(
    predictions: np.ndarray,
    correct: np.ndarray,
    score: np.ndarray,
    planning: np.ndarray,
    order: np.ndarray,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.zeros((len(order), len(grid)), dtype=int)
    errors = np.zeros_like(selected)
    plan_predictions = predictions[planning]
    plan_correct = correct[planning]
    plan_score = score[planning]
    for position, group in enumerate(order):
        group_mask = plan_predictions == group
        for threshold_index, threshold in enumerate(grid):
            mask = group_mask & (plan_score >= threshold)
            selected[position, threshold_index] = int(mask.sum())
            errors[position, threshold_index] = int((mask & ~plan_correct).sum())
    return selected, errors


def plugin_segment_tables(
    predictions: np.ndarray,
    correct: np.ndarray,
    score: np.ndarray,
    planning: np.ndarray,
    order: Sequence[int],
    certification_size: int,
    tau: float,
    delta: float,
    requested_units: int,
    grid: Iterable[float],
    semantic_labels: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return segment values, starts, powers, and semantic feasibility.

    Segment indices are inclusive.  The selected error plug-in is the Jeffreys
    posterior mean ``(e + 1/2) / (m + 1)`` frozen in the preregistration.
    """
    predictions = np.asarray(predictions)
    correct = np.asarray(correct, dtype=bool)
    score = np.asarray(score, dtype=float)
    planning = np.asarray(planning, dtype=int)
    order = np.asarray(order, dtype=int)
    grid = np.asarray(sorted({float(value) for value in grid}), dtype=float)
    if not len(planning) or not len(order) or not len(grid):
        raise ValueError("planning, order, and grid must be nonempty")
    if not 1 <= requested_units <= len(order):
        raise ValueError("requested_units must lie in [1, number of groups]")
    level = float(delta) / requested_units
    selected, errors = _group_threshold_counts(
        predictions, correct, score, planning, order, grid
    )
    selected_prefix = np.vstack((np.zeros(len(grid), dtype=int), np.cumsum(selected, axis=0)))
    error_prefix = np.vstack((np.zeros(len(grid), dtype=int), np.cumsum(errors, axis=0)))
    count = len(order)
    values = np.full((count, count), -np.inf, dtype=float)
    starts = np.full((count, count), np.nan, dtype=float)
    powers = np.zeros((count, count), dtype=float)
    upper = np.triu(np.ones((count, count), dtype=bool))
    feasible = upper.copy()
    semantic = None if semantic_labels is None else np.asarray(semantic_labels, dtype=object)
    if semantic is not None and len(semantic) != count:
        raise ValueError("semantic_labels must align with the supplied order")
    if semantic is not None:
        runs = np.cumsum(np.r_[0, semantic[1:] != semantic[:-1]])
        feasible &= runs[:, None] == runs[None, :]
    cutoffs = _passing_error_array(
        int(certification_size), 1.0 - float(tau), level
    )
    best_n = np.full((count, count), -1, dtype=int)
    for threshold_index, threshold in enumerate(grid):
        prefix_m = selected_prefix[:, threshold_index]
        prefix_e = error_prefix[:, threshold_index]
        m = prefix_m[1:][None, :] - prefix_m[:-1][:, None]
        e = prefix_e[1:][None, :] - prefix_e[:-1][:, None]
        m = np.maximum(m, 0)
        e = np.maximum(e, 0)
        q = m / len(planning)
        projected_n = np.floor(int(certification_size) * q).astype(int)
        r = (e + 0.5) / (m + 1.0)
        cutoff = cutoffs[projected_n]
        availability = np.where(
            (projected_n > 0) & (cutoff >= 0),
            binom.cdf(np.maximum(cutoff, 0), projected_n, r),
            0.0,
        )
        objective = q * availability
        better = feasible & (
            (objective > values + 1e-15)
            | ((np.abs(objective - values) <= 1e-15) & (projected_n > best_n))
        )
        values[better] = objective[better]
        starts[better] = threshold
        powers[better] = availability[better]
        best_n[better] = projected_n[better]
    return values, starts, powers, feasible


def oracle_segment_tables(
    probabilities: np.ndarray,
    order: Sequence[int],
    certification_size: int,
    tau: float,
    delta: float,
    requested_units: int,
    grid: Iterable[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Segment tables from a known group/error/score population distribution."""
    probabilities = np.asarray(probabilities, dtype=float)
    order = np.asarray(order, dtype=int)
    grid = np.asarray(tuple(grid), dtype=float)
    if probabilities.shape != (len(order), 2, len(grid)):
        if probabilities.shape[1:] != (2, len(grid)):
            raise ValueError("probabilities must have shape (groups, 2, grid)")
    ordered = probabilities[order]
    prefix = np.concatenate((
        np.zeros((1, 2, len(grid)), dtype=float),
        np.cumsum(ordered, axis=0),
    ))
    count = len(order)
    values = np.full((count, count), -np.inf, dtype=float)
    starts = np.full((count, count), np.nan, dtype=float)
    powers = np.zeros((count, count), dtype=float)
    feasible = np.triu(np.ones((count, count), dtype=bool))
    level = float(delta) / requested_units
    cutoffs = _passing_error_array(
        int(certification_size), 1.0 - float(tau), level
    )
    best_n = np.full((count, count), -1, dtype=int)
    # Convert score-bin mass to threshold-selected mass before segment sums.
    selected_by_group = np.cumsum(ordered.sum(axis=1)[:, ::-1], axis=1)[:, ::-1]
    errors_by_group = np.cumsum(ordered[:, 1, ::-1], axis=1)[:, ::-1]
    selected_prefix = np.vstack((np.zeros(len(grid)), np.cumsum(selected_by_group, axis=0)))
    error_prefix = np.vstack((np.zeros(len(grid)), np.cumsum(errors_by_group, axis=0)))
    for threshold_index, threshold in enumerate(grid):
        prefix_q = selected_prefix[:, threshold_index]
        prefix_e = error_prefix[:, threshold_index]
        selected_mass = prefix_q[1:][None, :] - prefix_q[:-1][:, None]
        error_mass = prefix_e[1:][None, :] - prefix_e[:-1][:, None]
        selected_mass = np.maximum(selected_mass, 0.0)
        error_mass = np.maximum(error_mass, 0.0)
        projected_n = np.floor(int(certification_size) * selected_mass).astype(int)
        error = np.divide(
            error_mass,
            selected_mass,
            out=np.ones_like(error_mass),
            where=selected_mass > 0,
        )
        cutoff = cutoffs[projected_n]
        availability = np.where(
            (projected_n > 0) & (cutoff >= 0),
            binom.cdf(np.maximum(cutoff, 0), projected_n, error),
            0.0,
        )
        objective = selected_mass * availability
        better = feasible & (
            (objective > values + 1e-15)
            | ((np.abs(objective - values) <= 1e-15) & (projected_n > best_n))
        )
        values[better] = objective[better]
        starts[better] = threshold
        powers[better] = availability[better]
        best_n[better] = projected_n[better]
    return values, starts, powers, feasible


def optimize_partition(
    order: Sequence[int],
    values: np.ndarray,
    starts: np.ndarray,
    powers: np.ndarray,
    feasible: np.ndarray,
    requested_units: int,
    group_count: int | None = None,
) -> FrontierPlan:
    """Exact dynamic program for a fixed order and additive segment values."""
    order = tuple(int(value) for value in order)
    count = len(order)
    requested_units = int(requested_units)
    if values.shape != (count, count) or starts.shape != (count, count):
        raise ValueError("segment tables must be square and align with order")
    if powers.shape != (count, count) or feasible.shape != (count, count):
        raise ValueError("power and feasibility tables must align with order")
    if not 1 <= requested_units <= count:
        raise ValueError("requested_units must lie in [1, number of groups]")
    dp = np.full((requested_units + 1, count + 1), -np.inf, dtype=float)
    previous = np.full((requested_units + 1, count + 1), -1, dtype=int)
    dp[0, 0] = 0.0
    for units in range(1, requested_units + 1):
        for end in range(units, count + 1):
            splits = np.arange(units - 1, end)
            valid = feasible[splits, end - 1] & np.isfinite(dp[units - 1, splits])
            if not valid.any():
                continue
            valid_splits = splits[valid]
            candidates = (
                dp[units - 1, valid_splits] + values[valid_splits, end - 1]
            )
            best_index = int(np.argmax(candidates))
            dp[units, end] = float(candidates[best_index])
            previous[units, end] = int(valid_splits[best_index])
    if not np.isfinite(dp[requested_units, count]):
        raise ValueError("no feasible partition for the requested unit count")
    segments = []
    end = count
    for units in range(requested_units, 0, -1):
        split = int(previous[units, end])
        if split < 0:
            raise RuntimeError("dynamic-program backtracking failed")
        segments.append((split, end - 1))
        end = split
    segments.reverse()
    total_groups = count if group_count is None else int(group_count)
    mapping = np.full(total_groups, -1, dtype=int)
    thresholds = []
    projected_units = 0.0
    for unit, (left, right) in enumerate(segments):
        for group in order[left : right + 1]:
            mapping[group] = unit
        thresholds.append(float(starts[left, right]))
        projected_units += float(powers[left, right])
    if np.any(mapping < 0):
        raise ValueError("order does not cover every group index")
    return FrontierPlan(
        requested_units=requested_units,
        order=order,
        mapping=tuple(int(value) for value in mapping),
        starts=tuple(thresholds),
        projected_coverage=float(dp[requested_units, count]),
        projected_certified_units=projected_units,
        segments=tuple(segments),
    )


def plugin_frontier_plan(
    predictions: np.ndarray,
    correct: np.ndarray,
    score: np.ndarray,
    planning: np.ndarray,
    certification_size: int,
    tau: float,
    delta: float,
    requested_units: int,
    grid: Iterable[float],
    order: Sequence[int] | None = None,
    semantic_by_group: Sequence[str] | None = None,
) -> FrontierPlan:
    """Convenience wrapper for the preregistered plug-in frontier planner."""
    groups = np.asarray(sorted(int(value) for value in np.unique(predictions)))
    if not np.array_equal(groups, np.arange(len(groups))):
        raise ValueError("predicted group indices must be contiguous from zero")
    if order is None:
        order = reliability_order(predictions, correct, score, planning, groups)
    order = np.asarray(order, dtype=int)
    semantic_labels = None
    if semantic_by_group is not None:
        semantic_by_group = np.asarray(semantic_by_group, dtype=object)
        semantic_labels = semantic_by_group[order]
    tables = plugin_segment_tables(
        predictions, correct, score, planning, order, certification_size,
        tau, delta, requested_units, grid, semantic_labels,
    )
    return optimize_partition(order, *tables, requested_units, len(groups))
