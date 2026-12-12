"""Finite exposure of a law on unordered, provenance-valid rooted-fragment pairs."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def partition(pairs, off, order, source, freq, prices, n_sources):
    """Sum legal pair weights with linear work in the participating inventories.

    Each inventory has one complement. Subtract shared single-witness mass
    before symmetrizing the triangle. Keep its legal diagonal exactly once.
    """
    totals = np.zeros(n_sources, np.float64)
    counts = np.zeros(n_sources, np.int64)
    z, count = 0.0, 0
    for x, y in pairs:
        left, right, diagonal, excluded = 0.0, 0.0, 0.0, 0.0
        illegal, equal = 0, 0
        for i in range(off[x], off[x + 1]):
            a = order[i]
            value = np.exp(np.float64(prices[a]))
            left += value
            if freq[a] == 1:
                totals[source[a]] += value
                counts[source[a]] += 1
            elif x == y:
                diagonal += value * value
                equal += 1
        for j in range(off[y], off[y + 1]):
            b = order[j]
            value = np.exp(np.float64(prices[b]))
            right += value
            if freq[b] == 1:
                excluded += totals[source[b]] * value
                illegal += counts[source[b]]
        for i in range(off[x], off[x + 1]):
            a = order[i]
            if freq[a] == 1:
                totals[source[a]] = 0.0
                counts[source[a]] = 0
        legal = (off[x + 1] - off[x]) * (off[y + 1] - off[y]) - illegal
        if legal:
            weight = left * right - excluded
            if x == y:
                legal = (legal + equal) // 2
                weight = (weight + diagonal) * 0.5
            if weight <= 0 or not np.isfinite(weight):
                raise ValueError("proposal weights outside numeric support")
            count += legal
            z += weight
    return z, count


def consolidate(route, address, probability):
    """Collapse duplicate actions, then count distinct paths to each graph.

    Every address has a lower bound independent of decomposition count (best
    route) and a retained probability (sum over all distinct selected routes).
    The full-search normalizer never depends on repetitions in the input tape.
    """
    if route.shape != address.shape or route.shape != probability.shape or route.ndim != 1:
        raise ValueError("misaligned routes")
    _, take, inv = np.unique(route, return_index=True, return_inverse=True)
    if (
        not np.array_equal(address[take][inv], address)
        or not np.array_equal(probability[take][inv], probability)
        or (probability <= 0).any()
        or not np.isfinite(probability).all()
        or probability[take].sum() > 1 + 1e-9
    ):
        raise ValueError("inconsistent route or normalizer")
    slots, indices = np.unique(address[take], return_inverse=True)
    values = np.zeros((len(slots), 3), np.float64)
    np.maximum.at(values[:, 0], indices, probability[take])
    np.add.at(values[:, 1], indices, probability[take])
    np.add.at(values[:, 2], indices, 1)
    return slots, values
