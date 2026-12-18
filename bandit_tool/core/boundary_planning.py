"""Planning, budget allocation, and certification procedures for the boundary studies.

This module extends the frozen planner in ``core.availability`` in four ways:

1. Segment tables can score a candidate with the Jeffreys plug-in availability
   (the paper's rule) or with the posterior-predictive availability, the exact
   Beta-Binomial average of the availability over the Jeffreys posterior of the
   unknown error rate.
2. Segment values can be weighted per declared scenario, so the planner can
   maximize scenario-balanced coverage instead of total traffic coverage.
3. A joint dynamic program chooses the partition and the per-unit familywise
   levels together, under the constraint that the levels sum to delta.
4. Four valid familywise procedures certify a frozen plan: Bonferroni
   fixed-sequence testing (the paper's procedure), its Sidak analogue, a
   graphical procedure that recycles the level of fully certified units, and a
   start-only weighted Holm procedure.

None of the planning functions inspects certification data.  Certification
functions receive only frozen maps, starts, and levels.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import binom

from bandit_tool.core import availability as frontier
from bandit_tool.core.matched_certification import GRID as _GRID

GRID = np.asarray(_GRID, dtype=float)


# ---------------------------------------------------------------------------
# Planning statistics
# ---------------------------------------------------------------------------

def group_threshold_counts(predictions, correct, score, rows, groups):
    """Selected counts and error counts per group and grid threshold."""
    predictions = np.asarray(predictions)[rows]
    correct = np.asarray(correct, dtype=bool)[rows]
    score = np.asarray(score, dtype=float)[rows]
    m = np.zeros((len(groups), len(GRID)), dtype=int)
    e = np.zeros_like(m)
    for i, g in enumerate(groups):
        mask = predictions == g
        s = score[mask]
        wrong = ~correct[mask]
        for t, threshold in enumerate(GRID):
            sel = s >= threshold
            m[i, t] = int(sel.sum())
            e[i, t] = int((sel & wrong).sum())
    return m, e


@lru_cache(maxsize=4096)
def cutoff_table(n_max, alpha, levels):
    """Passing cutoffs e*(n, alpha, level) for n = 0..n_max and each level."""
    out = np.full((n_max + 1, len(levels)), -1, dtype=int)
    for k, level in enumerate(levels):
        if level <= 0:
            continue
        out[:, k] = frontier._passing_error_array(int(n_max), float(alpha), float(min(level, 1 - 1e-12)))
    out.setflags(write=False)
    return out


def _betabinom_cdf_at(n, a, b, cutoffs):
    """Beta-Binomial CDF at several integer cutoffs for one (n, a, b)."""
    top = int(max(cutoffs.max(), -1))
    if top < 0:
        return np.zeros(len(cutoffs))
    k = np.arange(top + 1)
    logpmf = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
              + betaln(k + a, n - k + b) - betaln(a, b))
    cdf = np.cumsum(np.exp(logpmf))
    return np.where(cutoffs >= 0, cdf[np.clip(cutoffs, 0, top)], 0.0)


def availability(n, m, e, cut, rule):
    """Certificate availability for arrays n, m, e (same shape) at cutoffs cut[..., L].

    ``rule='jeffreys'`` plugs in (e + 1/2)/(m + 1); ``rule='predictive'`` averages
    the exact availability over the Beta(e + 1/2, m - e + 1/2) posterior.
    """
    n = np.asarray(n)
    out = np.zeros(n.shape + (cut.shape[-1],))
    if rule == "jeffreys":
        r = (e + 0.5) / (m + 1.0)
        for k in range(cut.shape[-1]):
            c = cut[..., k]
            out[..., k] = np.where((n > 0) & (c >= 0),
                                   binom.cdf(np.maximum(c, 0), np.maximum(n, 1), r), 0.0)
        return out
    if rule != "predictive":
        raise ValueError(rule)
    cache = {}
    flat_n, flat_m, flat_e = n.ravel(), np.asarray(m).ravel(), np.asarray(e).ravel()
    flat_cut = cut.reshape(-1, cut.shape[-1])
    flat_out = out.reshape(-1, cut.shape[-1])
    for i in range(len(flat_n)):
        nn = int(flat_n[i])
        if nn <= 0:
            continue
        key = (nn, int(flat_m[i]), int(flat_e[i]))
        if key not in cache:
            cache[key] = _betabinom_cdf_at(nn, flat_e[i] + 0.5, flat_m[i] - flat_e[i] + 0.5,
                                           flat_cut[i])
        flat_out[i] = cache[key]
    return out


# ---------------------------------------------------------------------------
# Segment tables over feasible contiguous segments of a frozen order
# ---------------------------------------------------------------------------

@dataclass
class SegmentTables:
    order: np.ndarray            # group ids in planning order
    segments: list               # list of (a, b) inclusive positions
    index: dict                  # (a, b) -> row in tables
    values: np.ndarray           # [P, L] best weighted value per level
    starts: np.ndarray           # [P, L] chosen start threshold per level
    projected_n: np.ndarray      # [P, L]
    raw_values: np.ndarray       # [P, L] unweighted traffic value (q * availability)
    levels: tuple
    weights: np.ndarray          # [P] segment weights


def feasible_segments(order, semantic=None, max_len=None):
    k = len(order)
    out = []
    for a in range(k):
        for b in range(a, k):
            if semantic is not None and semantic[order[b]] != semantic[order[a]]:
                break
            if max_len is not None and b - a + 1 > max_len:
                break
            out.append((a, b))
    return out


def segment_tables(m_group, e_group, n_plan, order, n_cert, tau, levels,
                   semantic=None, rule="jeffreys", scenario_weight=None):
    """Best start threshold and value for every feasible segment and level.

    ``m_group``/``e_group`` are planning counts indexed by group id.  The value of
    segment S at level gamma is w_S * max_t q_S(t) * availability, with ties broken
    toward larger projected support and then the lower threshold, as in the
    paper's planner.  ``scenario_weight`` maps a scenario name to its weight.
    """
    order = np.asarray(order, dtype=int)
    levels = tuple(float(x) for x in levels)
    segs = feasible_segments(order, semantic)
    om, oe = m_group[order], e_group[order]
    pm = np.vstack((np.zeros(len(GRID), dtype=int), np.cumsum(om, axis=0)))
    pe = np.vstack((np.zeros(len(GRID), dtype=int), np.cumsum(oe, axis=0)))
    a = np.array([s[0] for s in segs]); b = np.array([s[1] for s in segs])
    M = pm[b + 1] - pm[a]            # [P, T]
    E = pe[b + 1] - pe[a]
    q = M / float(n_plan)
    n = np.floor(n_cert * q).astype(int)
    cut_tab = cutoff_table(int(n_cert), 1.0 - tau, levels)
    cut = cut_tab[n]                 # [P, T, L]
    avail = availability(n, M, E, cut, rule)   # [P, T, L]
    raw = q[..., None] * avail
    if scenario_weight is None or semantic is None:
        w = np.ones(len(segs))
    else:
        w = np.array([scenario_weight[semantic[order[s[0]]]] for s in segs], dtype=float)
    P, T, L = raw.shape
    best = np.zeros((P, L), dtype=int)
    best_val = np.full((P, L), -np.inf)
    best_n = np.full((P, L), -1)
    for t in range(T):
        v = raw[:, t, :]
        nn = np.broadcast_to(n[:, t][:, None], (P, L))
        better = (v > best_val + 1e-15) | ((np.abs(v - best_val) <= 1e-15) & (nn > best_n))
        best[better] = t
        best_val[better] = v[better]
        best_n[better] = nn[better]
    starts = GRID[best]
    return SegmentTables(order=order, segments=segs, index={s: i for i, s in enumerate(segs)},
                         values=best_val * w[:, None], starts=starts, projected_n=best_n,
                         raw_values=best_val, levels=levels, weights=w)


# ---------------------------------------------------------------------------
# Dynamic programs
# ---------------------------------------------------------------------------

def dp_partition(tables, units, level_index=0, allowed=None):
    """Exact partition DP at one fixed level for the frozen order.

    ``allowed`` optionally restricts the positions [lo, hi) the partition must
    cover (used for within-scenario optimization at fixed unit counts).
    Returns a list of (a, b) segments.
    """
    lo, hi = (0, len(tables.order)) if allowed is None else allowed
    k = hi - lo
    if not 1 <= units <= k:
        raise ValueError("infeasible unit count")
    D = np.full((units + 1, k + 1), -np.inf)
    back = np.full((units + 1, k + 1), -1, dtype=int)
    D[0, 0] = 0.0
    for j in range(1, units + 1):
        for end in range(j, k + 1):
            best, arg = -np.inf, -1
            for split in range(j - 1, end):
                seg = (lo + split, lo + end - 1)
                p = tables.index.get(seg)
                if p is None or not np.isfinite(D[j - 1, split]):
                    continue
                cand = D[j - 1, split] + tables.values[p, level_index]
                if cand > best + 1e-15:
                    best, arg = cand, split
            D[j, end], back[j, end] = best, arg
    if not np.isfinite(D[units, k]):
        raise ValueError("no feasible partition")
    segs, end = [], k
    for j in range(units, 0, -1):
        split = back[j, end]
        segs.append((lo + split, lo + end - 1))
        end = split
    return segs[::-1]


def _maxplus(prev, v, idx, mask):
    """conv[g] = max_{g' <= g} prev[g - g'] + v[g']."""
    cand = prev[idx] + v[None, :]
    cand = np.where(mask, cand, -np.inf)
    arg = np.argmax(cand, axis=1)
    return cand[np.arange(len(prev)), arg], arg


def dp_joint(tables, units):
    """Joint partition and level allocation: levels on the grid sum to the total.

    ``tables.levels`` must be k * (delta / G) for k = 0..G.  Returns segments and
    the grid index of each segment's level.
    """
    L = len(tables.levels)
    G = L - 1
    gg = np.arange(L)
    idx = np.clip(gg[:, None] - gg[None, :], 0, G)
    mask = gg[None, :] <= gg[:, None]
    k = len(tables.order)
    D = np.full((units + 1, k + 1, L), -np.inf)
    D[0, 0, 0] = 0.0
    # Levels are monotone so unused budget never helps; allow it anyway.
    D[0, 0, :] = 0.0
    back_split = np.full((units + 1, k + 1, L), -1, dtype=int)
    back_level = np.full((units + 1, k + 1, L), -1, dtype=int)
    by_end = {}
    for (a, b), p in tables.index.items():
        by_end.setdefault(b, []).append((a, p))
    for j in range(1, units + 1):
        for end in range(j, k + 1):
            best = np.full(L, -np.inf); bs = np.full(L, -1); bl = np.full(L, -1)
            for a, p in by_end.get(end - 1, []):
                if a < j - 1 or not np.isfinite(D[j - 1, a]).any():
                    continue
                conv, arg = _maxplus(D[j - 1, a], tables.values[p], idx, mask)
                better = conv > best + 1e-15
                best[better] = conv[better]; bs[better] = a; bl[better] = arg[better]
            D[j, end], back_split[j, end], back_level[j, end] = best, bs, bl
    if not np.isfinite(D[units, k, G]):
        raise ValueError("no feasible joint plan")
    segs, lev, end, g = [], [], k, G
    for j in range(units, 0, -1):
        a, l = back_split[j, end, g], back_level[j, end, g]
        segs.append((a, end - 1)); lev.append(l)
        end, g = a, g - l
    return segs[::-1], lev[::-1]


def allocate_levels(unit_values):
    """Max-plus allocation of G level steps over frozen units ([J, L] values)."""
    J, L = unit_values.shape
    G = L - 1
    gg = np.arange(L)
    idx = np.clip(gg[:, None] - gg[None, :], 0, G)
    mask = gg[None, :] <= gg[:, None]
    D = np.zeros((J + 1, L))
    D[0] = 0.0
    back = np.zeros((J + 1, L), dtype=int)
    for j in range(J):
        D[j + 1], back[j + 1] = _maxplus(D[j], unit_values[j], idx, mask)
    alloc, g = [], G
    for j in range(J, 0, -1):
        alloc.append(back[j, g]); g -= back[j, g]
    return alloc[::-1]


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------

def segments_to_map(tables, segs, group_count):
    mapping = np.full(group_count, -1, dtype=int)
    for u, (a, b) in enumerate(segs):
        mapping[tables.order[a:b + 1]] = u
    if (mapping < 0).any():
        raise ValueError("partition does not cover all groups")
    return mapping


def constrained_order(reliability, semantic):
    rank = {int(g): i for i, g in enumerate(reliability)}
    return np.asarray(sorted(reliability, key=lambda g: (semantic[g], rank[int(g)])), dtype=int)


def scenario_blocks(order, semantic):
    """Contiguous [lo, hi) position ranges of each scenario in a constrained order."""
    blocks, lo = {}, 0
    for pos in range(1, len(order) + 1):
        if pos == len(order) or semantic[order[pos]] != semantic[order[lo]]:
            blocks[semantic[order[lo]]] = (lo, pos)
            lo = pos
    return blocks


def allocate_counts(blocks, support_by_scenario, units, rule):
    """Units per scenario: one each, then extras by a fixed rule.

    ``support``: give the next unit to the scenario with the largest support per
    current unit (the paper's baseline).  ``smallest``: give units to the
    scenario with the smallest total support until it is fully split, then the
    next smallest (spend required granularity where it costs the least traffic).
    """
    names = sorted(blocks)
    size = {s: blocks[s][1] - blocks[s][0] for s in names}
    alloc = {s: 1 for s in names}
    while sum(alloc.values()) < units:
        eligible = [s for s in names if alloc[s] < size[s]]
        if not eligible:
            raise ValueError("too many units")
        if rule == "support":
            chosen = max(eligible, key=lambda s: (support_by_scenario[s] / alloc[s], -names.index(s)))
        elif rule == "smallest":
            chosen = min(eligible, key=lambda s: (support_by_scenario[s], names.index(s)))
        else:
            raise ValueError(rule)
        alloc[chosen] += 1
    return alloc


def _balanced_local(local_order, support, units):
    """The paper's support-balanced rule within one block (falls back to equal count)."""
    mapping = np.empty(len(local_order), dtype=int)
    total = float(support[local_order].sum())
    cumulative = 0.0
    for i, g in enumerate(local_order):
        mapping[i] = min(units - 1, int(cumulative * units / max(total, 1.0)))
        cumulative += float(support[g])
    if len(np.unique(mapping)) != units:
        mapping = np.array([min(units - 1, r * units // len(local_order)) for r in range(len(local_order))])
    return mapping


def map_from_counts(order, blocks, counts, support, group_count, grouping, tables=None):
    """Build a constrained map with fixed units per scenario.

    ``grouping='support'`` uses support balancing within each scenario;
    ``grouping='dp'`` runs the availability DP within each scenario at the
    supplied unit count (requires ``tables`` at the plan's equal level).
    """
    mapping = np.full(group_count, -1, dtype=int)
    offset = 0
    for s in sorted(blocks):
        lo, hi = blocks[s]
        local = order[lo:hi]
        c = counts[s]
        if grouping == "support":
            loc = _balanced_local(local, support, c)
            mapping[local] = loc + offset
        elif grouping == "dp":
            segs = dp_partition(tables, c, 0, allowed=(lo, hi))
            for u, (a, b) in enumerate(segs):
                mapping[order[a:b + 1]] = offset + u
        else:
            raise ValueError(grouping)
        offset += c
    return mapping


def counts_of_map(mapping, semantic, names):
    return {s: len({int(mapping[g]) for g in range(len(mapping)) if semantic[g] == s}) for s in names}


# ---------------------------------------------------------------------------
# Starts and per-unit level tables for a frozen map
# ---------------------------------------------------------------------------

def unit_value_table(m_group, e_group, n_plan, mapping, n_cert, tau, levels, rule="jeffreys"):
    """[J, L] best value and [J, L] start threshold for each unit of a frozen map."""
    J = int(mapping.max()) + 1
    M = np.stack([m_group[mapping == u].sum(axis=0) for u in range(J)])
    E = np.stack([e_group[mapping == u].sum(axis=0) for u in range(J)])
    q = M / float(n_plan)
    n = np.floor(n_cert * q).astype(int)
    cut = cutoff_table(int(n_cert), 1.0 - tau, tuple(float(x) for x in levels))[n]
    raw = q[..., None] * availability(n, M, E, cut, rule)
    best = np.zeros((J, len(levels)), dtype=int)
    best_val = np.full((J, len(levels)), -np.inf)
    best_n = np.full((J, len(levels)), -1)
    for t in range(len(GRID)):
        v = raw[:, t, :]
        nn = np.broadcast_to(n[:, t][:, None], v.shape)
        better = (v > best_val + 1e-15) | ((np.abs(v - best_val) <= 1e-15) & (nn > best_n))
        best[better] = t; best_val[better] = v[better]; best_n[better] = nn[better]
    return best_val, GRID[best]


# ---------------------------------------------------------------------------
# Certification procedures (all valid familywise procedures at level delta)
# ---------------------------------------------------------------------------

def unit_chains(predictions, correct, score, rows, mapping, starts, tau):
    """Per unit: p-values of the descending threshold chain and its grid indices.

    The p-value of threshold t is BinCDF(E_t; n_t, alpha); by the paper's exact
    identity, the Clopper-Pearson rule at level gamma passes iff p <= gamma
    (and n_t > 0).  Chains start at the planned grid start and run down to zero.
    """
    alpha = 1.0 - tau
    pred, corr, sc = predictions[rows], correct[rows], score[rows]
    chains = []
    for u in range(len(starts)):
        mask = np.isin(pred, np.flatnonzero(mapping == u))
        s, wrong = sc[mask], ~corr[mask]
        start_idx = int(np.searchsorted(GRID, starts[u] - 1e-12, side="left"))
        start_idx = min(start_idx, len(GRID) - 1)
        idx = np.arange(start_idx, -1, -1)
        p = np.ones(len(idx))
        for i, t in enumerate(idx):
            sel = s >= GRID[t]
            n = int(sel.sum())
            if n > 0:
                e = int((sel & wrong).sum())
                p[i] = 1.0 if e >= n else float(binom.cdf(e, n, alpha))
        chains.append((idx, p))
    return chains


def _passes(p, level):
    fail = np.flatnonzero(p > level)
    return len(p) if len(fail) == 0 else int(fail[0])


def certify(chains, levels, delta, procedure):
    """Certified grid index per unit (or None) under a valid familywise procedure.

    ``levels`` are the frozen per-unit Bonferroni levels (summing to <= delta).
    bonferroni : fixed-sequence test of each chain at its level.
    sidak      : weighted Sidak levels 1-(1-delta)^(level/delta); valid because unit
                 outcomes are independent given the unit support counts.
    graph      : graphical procedure; a chain whose every threshold passes
                 releases its level to the remaining chains in proportion to their
                 initial levels (uniformly if those are all zero).
    holm_start : one test per unit at its planned start, weighted Holm via the
                 same graphical update.
    """
    levels = np.asarray(levels, dtype=float)
    J = len(chains)
    if procedure == "sidak":
        w = levels / delta
        lv = 1.0 - (1.0 - delta) ** w
        passes = [_passes(chains[u][1], lv[u]) for u in range(J)]
    elif procedure == "bonferroni":
        passes = [_passes(chains[u][1], levels[u]) for u in range(J)]
    elif procedure in ("graph", "holm_start"):
        use = [c[1] if procedure == "graph" else c[1][:1] for c in chains]
        w0 = levels / delta
        w = w0.copy()
        done = np.zeros(J, dtype=bool)
        while True:
            passes = [_passes(use[u], delta * w[u]) for u in range(J)]
            newly = [u for u in range(J) if not done[u] and passes[u] == len(use[u]) and len(use[u]) > 0]
            if not newly:
                break
            for u in newly:
                done[u] = True
                rest = np.flatnonzero(~done)
                if len(rest) == 0:
                    w[u] = 0.0
                    continue
                share = w0[rest]
                share = share / share.sum() if share.sum() > 0 else np.full(len(rest), 1.0 / len(rest))
                w[rest] += w[u] * share
                w[u] = 0.0
        # Released (fully rejected) chains keep all their rejections.
        passes = [len(use[u]) if done[u] else _passes(use[u], delta * w[u]) for u in range(J)]
    else:
        raise ValueError(procedure)
    # A zero level never passes because every p-value is strictly positive.
    return [None if passes[u] == 0 else int(chains[u][0][passes[u] - 1]) for u in range(J)]


# ---------------------------------------------------------------------------
# Evaluation on an independent deployment sample
# ---------------------------------------------------------------------------

def evaluate(predictions, correct, score, rows, mapping, certified, semantic=None):
    pred, corr, sc = predictions[rows], correct[rows], score[rows]
    served = np.zeros(len(rows), dtype=bool)
    unit_of = np.full(len(rows), -1)
    valid = pred >= 0
    unit_of[valid] = mapping[pred[valid]]
    for u, t in enumerate(certified):
        if t is None:
            continue
        served |= (unit_of == u) & (sc >= GRID[t])
    out = {"coverage": float(served.mean()),
           "precision": float(corr[served].mean()) if served.any() else None,
           "certified_units": int(sum(t is not None for t in certified))}
    if semantic is not None:
        names = sorted(set(semantic))
        scen = np.array([semantic[p] if p >= 0 else None for p in pred], dtype=object)
        per = []
        available = set()
        for u, t in enumerate(certified):
            if t is not None:
                available |= {semantic[g] for g in np.flatnonzero(mapping == u)}
        for s in names:
            m = scen == s
            per.append(float(served[m].mean()) if m.any() else 0.0)
        out["balanced_coverage"] = float(np.mean(per))
        out["scenarios_with_service"] = len(available)
        out["scenarios_half_served"] = int(sum(x >= 0.5 for x in per))
    return out
