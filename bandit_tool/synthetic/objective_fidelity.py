"""Independent finite multinomial reference for partition objective fidelity."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from scipy.special import gammaln, xlogy
from scipy.stats import binom
from bandit_tool import paths

try:
    from .power_frontier import integrated_start_coverage, optimize_partition
except ImportError:
    from bandit_tool.core.availability import integrated_start_coverage, optimize_partition


@lru_cache(maxsize=8)
def count_states(n):
    rows = [(a, b, c, d, n-a-b-c-d)
            for a in range(n+1) for b in range(n-a+1)
            for c in range(n-a-b+1) for d in range(n-a-b-c+1)]
    counts = np.asarray(rows, dtype=int)
    coefficients = gammaln(n+1)-gammaln(counts+1).sum(axis=1)
    return counts, coefficients


@lru_cache(maxsize=64)
def passing_masks(n, tau, level):
    counts, _ = count_states(n)
    high_n = counts[:, :2].sum(axis=1)
    total_n = counts[:, :4].sum(axis=1)
    high = (high_n > 0) & (binom.cdf(counts[:, 1], high_n, 1-tau) <= level)
    low = (total_n > 0) & (binom.cdf(counts[:, 1]+counts[:, 3], total_n, 1-tau) <= level)
    return high, low


def exact_segment(probabilities, n, tau, level):
    """Return threshold-0/1 values via direct multinomial enumeration."""
    probabilities = np.asarray(probabilities, dtype=float)
    counts, coefficients = count_states(n)
    mass = np.exp(coefficients+xlogy(counts, probabilities).sum(axis=1))
    normalization_error = abs(float(mass.sum())-1)
    if normalization_error > 2e-12:
        raise AssertionError(normalization_error)
    high, low = passing_masks(n, tau, level)
    q_high, q_all = probabilities[:2].sum(), probabilities[:4].sum()
    start = np.asarray([q_all*mass[low].sum(), q_high*mass[high].sum()])
    deployed = np.asarray([start[0], start[1]+(q_all-q_high)*mass[high & low].sum()])
    integrated, projected = [], []
    for q, e in [(q_all, probabilities[1]+probabilities[3]), (q_high, probabilities[1])]:
        r = e/q if q else 0.
        integrated.append(integrated_start_coverage(n, q, r, tau, level))
        m = int(np.floor(n*q))
        # Independent direct test inversion rather than production cutoff helper.
        passing = [k for k in range(m+1) if m and binom.cdf(k, m, 1-tau) <= level]
        projected.append(q*binom.cdf(max(passing), m, r) if passing else 0.)
    discrepancy = float(np.max(np.abs(start-integrated)))
    if discrepancy > 2e-12 or np.any(start > deployed+2e-12):
        raise AssertionError((start, integrated, deployed))
    return {'projected': np.asarray(projected), 'integrated': start,
            'deployed': deployed, 'normalization_error': normalization_error,
            'integration_error': discrepancy}


def set_partitions(items):
    if not items:
        yield ()
        return
    first, *rest = items
    for partition in set_partitions(rest):
        yield ((first,),)+partition
        for j in range(len(partition)):
            yield partition[:j]+((first,)+partition[j],)+partition[j+1:]


def contiguous_partitions(order, units):
    for cuts in itertools.combinations(range(1, len(order)), units-1):
        bounds = (0,)+cuts+(len(order),)
        yield tuple(tuple(sorted(order[a:b])) for a, b in zip(bounds, bounds[1:]))


def choose(partitions, segments, objective):
    choices = []
    for partition in partitions:
        starts = tuple(int(np.argmax(segments[s][objective])) for s in partition)
        value = sum(segments[s][objective][t] for s, t in zip(partition, starts))
        deployed = sum(segments[s]['deployed'][t] for s, t in zip(partition, starts))
        choices.append((float(value), partition, starts, float(deployed)))
    choices.sort(key=lambda x: (-x[0], x[1], x[2]))
    value, partition, starts, deployed = choices[0]
    return {'objective_value': value, 'partition': partition, 'starts': starts,
            'deployed_coverage': deployed}


def run_cell(n, tau, units, traffic):
    weights = np.asarray([.25]*4 if traffic == 'balanced' else [.55, .25, .15, .05])
    high = np.asarray([.25, .5, .75, .4])
    eh, el = np.asarray([.01, .04, .08, .02]), np.asarray([.45, .3, .2, .55])
    population = weights[:, None]*np.column_stack((high*(1-eh), high*eh, (1-high)*(1-el), (1-high)*el))
    order = tuple(int(x) for x in np.lexsort((np.arange(4), -high, high*eh+(1-high)*el)))
    segments = {}
    for size in range(1, 5):
        for subset in itertools.combinations(range(4), size):
            selected = population[list(subset)].sum(axis=0)
            probabilities = np.r_[selected, max(0., 1-selected.sum())]
            probabilities /= probabilities.sum()
            segments[subset] = exact_segment(probabilities, n, tau, .2/units)
    contiguous = list(contiguous_partitions(order, units))
    arbitrary = sorted(p for p in set_partitions(list(range(4))) if len(p) == units)
    methods = {key: choose(contiguous, segments, key) for key in ['projected', 'integrated', 'deployed']}
    methods['unrestricted'] = choose(arbitrary, segments, 'deployed')
    dp_errors = []
    for objective in ['projected', 'integrated', 'deployed']:
        values = np.full((4, 4), -np.inf)
        starts = np.zeros((4, 4))
        for a in range(4):
            for b in range(a, 4):
                scores = segments[tuple(sorted(order[a:b+1]))][objective]
                starts[a, b] = np.argmax(scores)
                values[a, b] = scores.max()
        plan = optimize_partition(order, values, starts, np.zeros((4, 4)), np.triu(np.ones((4, 4), dtype=bool)), units)
        dp_errors.append(abs(plan.projected_coverage-methods[objective]['objective_value']))
    if max(dp_errors) > 2e-12:
        raise AssertionError(dp_errors)
    return {'N': n, 'tau': tau, 'delta': .2, 'J': units, 'traffic': traffic,
            'order': order, 'methods': methods,
            'integrated_minus_projected_deployed': methods['integrated']['deployed_coverage']-methods['projected']['deployed_coverage'],
            'starting_surrogate_regret': methods['deployed']['deployed_coverage']-methods['integrated']['deployed_coverage'],
            'order_regret': methods['unrestricted']['deployed_coverage']-methods['deployed']['deployed_coverage'],
            'max_dp_error': max(dp_errors),
            'max_normalization_error': max(s['normalization_error'] for s in segments.values()),
            'max_integration_error': max(s['integration_error'] for s in segments.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=paths.RESULTS / 'objective_fidelity')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    rows = []
    for n, tau, units, traffic in itertools.product([20, 30, 40], [.7, .8], [1, 2, 3], ['balanced', 'skewed']):
        row = run_cell(n, tau, units, traffic)
        rows.append(row)
        print(f'Completed {len(rows)}/36: N={n}, tau={tau}, J={units}, traffic={traffic}', flush=True)
    summary = {'cells': len(rows)}
    for key in ['integrated_minus_projected_deployed', 'starting_surrogate_regret', 'order_regret']:
        values = np.asarray([r[key] for r in rows])
        summary[key] = {'mean': float(values.mean()), 'min': float(values.min()), 'max': float(values.max()),
                        'positive': int((values > 1e-12).sum()), 'zero': int((np.abs(values) <= 1e-12).sum()), 'negative': int((values < -1e-12).sum())}
    files = [Path(__file__), paths.PACKAGE / 'core/availability.py']
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    manifest = {'source_revision': revision.stdout.strip() if revision.returncode == 0 else 'unavailable-in-source-archive',
                'python': platform.python_version(), 'numpy': np.__version__, 'wall_seconds': time.time()-start,
                'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    for name, data in [('raw.json', rows), ('aggregate.json', summary), ('manifest.json', manifest)]:
        (args.output/name).write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
