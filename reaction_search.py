"""Bounded equilibrium targets for the discrete rigid-cap optimiser."""
from itertools import combinations
from math import ceil, comb
from random import Random

import numpy as np


def reaction_targets(locations, design, mx, my, ceiling, rotate, omit, budget):
    """Yield support indices and statically admissible design reactions.

    For one free reaction, intersect the equilibrium line with every bound.
    In higher dimensions sample feasible chords through the least-norm point
    or a bounded projection. This is a search, not an infeasibility proof.
    """
    n = len(locations)
    rng = Random(0)
    basis = np.array([(1., y, -x) for x, y in locations]).T
    rhs = np.array([design, mx, my])
    if not rotate:
        basis, rhs = basis[:1], rhs[:1]
    rank = len(rhs)
    minimum = max(rank, ceil(design / ceiling)) if omit else n
    if minimum > n:
        return

    def subsets(count, samples):
        if comb(n, count) <= samples:
            yield from combinations(range(n), count)
        else:
            seen = set()
            for _ in range(samples):
                subset = tuple(sorted(rng.sample(range(n), count)))
                if subset not in seen:
                    seen.add(subset)
                    yield subset

    counts = [minimum]
    if n > minimum:
        counts.extend([n, *range(minimum + 1, n)])
    for count in counts:
        samples = budget if count == minimum else max(8, budget // len(counts))
        for subset in subsets(count, samples):
            a = basis[:, subset]
            slack = count * ceiling - design
            residual = a.sum(axis=1) * ceiling - rhs
            if (np.any(residual < a.min(axis=1)*slack - 1e-8)
                    or np.any(residual > a.max(axis=1)*slack + 1e-8)):
                continue
            q, _, r, _ = np.linalg.lstsq(a, rhs, rcond=None)
            if r < rank:
                continue
            if count == rank + 1:
                direction = np.linalg.svd(a)[2][-1]
            else:
                if q.min() < 0 or q.max() > ceiling:
                    # Alternating projections keep each trial on the affine plane.
                    projector = np.linalg.pinv(a)
                    for _ in range(12):
                        clipped = q.clip(0, ceiling)
                        q = clipped + projector @ (rhs - a @ clipped)
                        if q.min() >= -1e-9 and q.max() <= ceiling + 1e-9:
                            break
                if q.min() < -1e-9 or q.max() > ceiling + 1e-9:
                    continue
                yield subset, q.clip(0, ceiling)
                if count == rank:
                    continue
                v = np.array([rng.uniform(-1, 1) for _ in subset])
                direction = v - np.linalg.lstsq(a, a @ v, rcond=None)[0]
            moving = np.abs(direction) > 1e-12
            if not moving.any() or np.any((~moving) & ((q < -1e-9) | (q > ceiling + 1e-9))):
                continue
            ends = np.array([-q[moving], ceiling - q[moving]]) / direction[moving]
            lo, hi = ends.min(axis=0).max(), ends.max(axis=0).min()
            if lo > hi + 1e-9:
                continue
            for t in (0.5, 0., 1., 0.25, 0.75):
                target = q + (lo + t * (hi - lo)) * direction
                if np.max(abs(a @ target - rhs)) < 1e-7:
                    yield subset, target.clip(0, ceiling)


def search_reactions(locations, design, mx, my, rotate, omit, rows, capacities,
                     costs, budget, evaluate):
    """Size for balanced targets, then correct against actual elastic reactions."""
    n = len(locations)
    ceiling = max(capacities)
    catalogue = range(len(rows))
    strongest = max(catalogue, key=capacities.__getitem__)
    trials = {}
    def run(indices):
        if indices not in trials and len(trials) < budget:
            trials[indices] = evaluate(indices)
        return trials.get(indices)

    def resize(subset, target):
        indices = [-1] * n
        for i, q in zip(subset, target):
            if omit and q <= 1e-10:
                continue
            indices[i] = next(k for k in catalogue if capacities[k] >= q)
        return tuple(indices)

    # Reserve part of the budget for discrete alternatives and stiffness changes.
    sources = reaction_targets(locations, design, mx, my, ceiling, rotate, omit, budget)
    starts = {}
    for subset, target in sources:
        indices = resize(subset, target)
        starts.setdefault(indices, (subset, target))
        if len(starts) >= max(1, int(8 * budget**0.5)):
            break
    ranked = sorted(starts, key=lambda idx: sum(costs[k] for k in idx))
    for initial in ranked:
        if len(trials) >= max(1, 2 * budget // 3):
            break
        subset, target = starts[initial]
        indices = initial
        cycle = set()
        for _ in range(12):
            if indices in cycle:
                break
            cycle.add(indices)
            result = run(indices)
            if result is None:
                break
            score, loads = result
            actual = np.array([loads[i] for i in subset])
            delta = actual - target
            if np.max(abs(delta)) < 1e-7:
                break
            # A common step preserves all equilibrium equations. Limit that
            # step to the box rather than clipping individual loads.
            step = 0.65
            for q, d in zip(target, delta):
                if d > 0:
                    step = min(step, (ceiling - q) / d)
                elif d < 0:
                    step = min(step, -q / d)
            target = (target + step * delta).clip(0, ceiling)
            indices = resize(subset, target)

    # Retain the full catalogue. First try the next depth, the cheapest
    # adequate size of each diameter and the strongest group. Then explore
    # other single-position alternatives around the most promising solutions.
    def leaders():
        return sorted((v[0], idx, v[1]) for idx, v in trials.items() if v is not None)

    for _, idx, loads in leaders()[:32]:
        active = [i for i, k in enumerate(idx) if k != -1]
        run(tuple(strongest if k != -1 else -1 for k in idx))
        for i in active:
            choices = {}
            for k in catalogue:
                if capacities[k] >= loads[i] and k != idx[i]:
                    choices.setdefault(rows[k].diameter_m, k)
            for k in choices.values():
                run(idx[:i] + (k,) + idx[i+1:])
    for _, idx, _ in leaders()[:3]:
        for i, current in enumerate(idx):
            if current == -1:
                continue
            for k in catalogue:
                if sum(capacities[j] for j in idx) - capacities[current] + capacities[k] < design:
                    continue
                if len(trials) >= budget:
                    return
                run(idx[:i] + (k,) + idx[i+1:])
