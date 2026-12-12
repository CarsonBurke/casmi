"""Account for physical work when comparing two equal-size acquisition plans.

This retrospective projection uses realized incidence counts for the union.
Scores from the continuation and outcomes must never enter it.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _exchange(deviation, price, cost):
    """Minimize (lost utility - restored utility) / net resource relief.

    At all feasible endpoint pairs the numerator is nonnegative because the
    starting plan chose the largest marginal utilities. Dinkelbach's update
    therefore has separable max/min at each strictly improving step.
    """
    high = low = -1
    for i, d in enumerate(deviation):
        if d > 0 and (high < 0 or cost[i] > cost[high]):
            high = i
        elif d < 0 and (low < 0 or cost[i] < cost[low]):
            low = i
    if high < 0 or low < 0 or cost[high] <= cost[low]:
        raise ValueError("no saving toward baseline")
    ratio = (price[high] - price[low]) / (cost[high] - cost[low])
    if ratio < 0:
        raise ValueError("negative marginal loss from nonmaximal plan")
    while ratio > 0:
        best_high = best_low = -1
        left = np.inf
        right = -np.inf
        for i, d in enumerate(deviation):
            if not d:
                continue
            relative = price[i] - ratio * cost[i]
            if d > 0 and relative < left:
                left = relative
                best_high = i
            if d < 0 and relative > right:
                right = relative
                best_low = i
        if left >= right:
            break
        den = cost[best_high] - cost[best_low]
        if den <= 0:
            break
        updated = (price[best_high] - price[best_low]) / den
        if updated < 0:
            raise ValueError("inconsistent marginal order")
        if updated >= ratio:
            break
        high, low = best_high, best_low
        ratio = updated
    return high, low


@njit(cache=True)
def _counter(off, cumulative, reference, requested, profit):
    count = requested.copy()
    delta = count - reference
    n = len(reference)
    width = cumulative.shape[1]
    target = np.zeros(width, np.int64)
    total = np.zeros(width, np.int64)
    marginal = np.empty(n)
    expense = np.empty(n)
    weight = np.zeros(width)
    for i in range(n):
        first = off[i]
        for j in range(width):
            target[j] += cumulative[first + reference[i], j] - cumulative[first, j]
            total[j] += cumulative[first + count[i], j] - cumulative[first, j]
    while True:
        excess = False
        for j in range(width):
            excess |= total[j] > target[j]
            norm = max(float(target[j]), 1.0)
            weight[j] = max(float(total[j] - target[j]), 0.0) / (norm * norm)
        if not excess:
            return count
        for i in range(n):
            d = delta[i]
            if d == 0:
                continue
            idx = off[i] + count[i]
            marginal[i] = profit[idx - 1] if d > 0 else profit[idx]
            amount = 0.0
            for j in range(width):
                amount += weight[j] * (cumulative[idx, j] - cumulative[idx - d, j])
            expense[i] = amount / d
        donor, receiver = _exchange(delta, marginal, expense)
        left = off[donor] + count[donor] - 1
        right = off[receiver] + count[receiver]
        for j in range(width):
            total[j] += cumulative[right + 1, j] - cumulative[right, j]
            total[j] -= cumulative[left + 1, j] - cumulative[left, j]
        count[donor] -= 1
        count[receiver] += 1
        delta[donor] -= 1
        delta[receiver] += 1


def spend(off, count, cumulative):
    """Exact sum of each work axis over all prefixes."""
    return (cumulative[off[:-1] + count] - cumulative[off[:-1]]).sum(0)


def project(off, reference, requested, profit, cost):
    """Retreat only toward reference until *all* real resource bounds hold.

    Each pair exchange is chosen on the mean outstanding expense direction.
    A single step need not lower every cost. Total displacement from reference
    decreases by two, and the reference is always feasible.
    """
    if not (
        all(v.ndim == 1 and v.dtype.kind == "i" for v in (off, reference, requested))
        and len(off) > 0
        and off[0] == 0
        and (np.diff(off) >= 0).all()
        and requested.shape == reference.shape == (len(off) - 1,)
        and all(((c >= 0) & (c <= np.diff(off))).all() for c in (reference, requested))
        and int(reference.sum()) == int(requested.sum())
        and cost.ndim == 2
        and len(cost) == off[-1]
        and cost.dtype.kind in "ui"
        and (cost >= 0).all()
        and profit.shape == (len(cost),)
        and np.isfinite(profit).all()
        and (profit >= 0).all()
    ):
        raise ValueError("invalid work allocation")
    prefix = np.zeros((len(cost) + 1, cost.shape[1]), np.int64)
    np.cumsum(cost, axis=0, dtype=np.int64, out=prefix[1:])
    if (prefix < 0).any():
        raise ValueError("work axis overflow")
    choice = _counter(off, prefix, reference, requested, profit)
    if not (
        choice.sum() == reference.sum()
        and (choice >= np.minimum(reference, requested)).all()
        and (choice <= np.maximum(reference, requested)).all()
        and (spend(off, choice, prefix) <= spend(off, reference, prefix)).all()
    ):
        raise ValueError("unmatched physical work")
    return choice
