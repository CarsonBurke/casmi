"""Bounded unseeded trajectory search on integer C/N/O drawings.

Elements are zero-based 0,1,2 for C,N,O. The primary state is the list of
bond *units*. A double bond has two entries. Every local move conserves the
total, so respecting endpoint capacities preserves the hydrogen inventory.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from math import prod

import numpy as np
from numba import njit

# A multiset of at most four (element, order) pairs has a unique prime product.
_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23)
_PRODUCTS = [prod(x) for k in range(5) for x in combinations_with_replacement(_PRIMES, k)]
_STAR = np.zeros(max(_PRODUCTS) + 1, np.int16)
_STAR[_PRODUCTS] = np.arange(len(_PRODUCTS))
_STARS = len(_PRODUCTS)
_EDGE = 3 * _STARS
_ANGLE = _EDGE + 12 * 12 * 3
_RING = _ANGLE + 12 * 12
WIDTH = _RING + 12 * 5
MAX_N = 22


@njit(cache=True)
def _ring(i, neigh, count, mask):
    """Shortest simple cycle through i up to length six, or zero.

    A cycle through the center is a path between two neighbors after dropping
    the center. The shortest paths of lengths 1,2,3,4 suffice.
    """
    best = 7
    keep = ~(1 << i)
    for p in range(count[i]):
        a = neigh[i, p]
        for q in range(p):
            b = neigh[i, q]
            if (mask[a] >> b) & 1:
                return 1
            if mask[a] & mask[b] & keep:
                best = 4
            if best == 4:
                continue
            for x in range(count[a]):
                u = neigh[a, x]
                if u == i:
                    continue
                if mask[u] & mask[b] & keep:
                    best = 5
                if best == 5:
                    continue
                for y in range(count[b]):
                    v = neigh[b, y]
                    if v != i and mask[u] & mask[v] & keep:
                        best = 6
    return best - 2 if best < 7 else 0


@njit(cache=True)
def _codes(z, g, out):
    """Emit at most 10*n factor indices. Negative length means invalid."""
    n = len(z)
    neigh = np.empty((n, 4), np.int32)
    count = np.zeros(n, np.int32)
    mask = np.zeros(n, np.int64)
    types = np.empty(n, np.int32)
    for i in range(n):
        degree, code = 0, 1
        for j in range(n):
            d = int(g[i, j])
            if d == 0:
                continue
            degree += d
            if d < 0 or d > 3 or i == j or degree > 4 - z[i]:
                return -1
            code *= _PRIMES[z[j] * 3 + d - 1]
            neigh[i, count[i]] = j
            count[i] += 1
            mask[i] |= 1 << j
        if degree == 0:
            return -1
        types[i] = 4 * z[i] + degree - 1
        out[i] = _STARS * z[i] + _STAR[code]

    # Grow the component of vertex 0 once. Never use a disconnected draw.
    reached, active = 1, 1
    while active:
        bit = active & -active
        active ^= bit
        # For <=22 vertices the logarithm is exact on these powers of two.
        new = mask[int(np.log2(bit))] & ~reached
        reached |= new
        active |= new
    if reached != (1 << n) - 1:
        return -1

    k = n
    for i in range(n):
        out[k] = _RING + 5 * types[i] + _ring(i, neigh, count, mask)
        k += 1
        for p in range(count[i]):
            j = neigh[i, p]
            x, y = types[i], types[j]
            if j > i:
                out[k] = _EDGE + 3 * (12 * min(x, y) + max(x, y)) + g[i, j] - 1
                k += 1
            for q in range(p):
                w = types[neigh[i, q]]
                out[k] = _ANGLE + 12 * min(w, y) + max(w, y)
                k += 1
    return k


def indices(z, graph):
    z = np.ascontiguousarray(z, dtype=np.int32)
    g = np.asarray(graph)
    if z.ndim != 1 or not 2 <= len(z) <= MAX_N or z.min() < 0 or z.max() > 2:
        raise ValueError("invalid inventory")
    if (
        g.shape != (len(z), len(z))
        or g.dtype.kind not in "iu"
        or np.any(g < 0)
        or np.any(g > 3)
        or not np.array_equal(g.T, g)
    ):
        raise ValueError("invalid bonds")
    out = np.empty(10 * len(z), np.int32)
    end = _codes(z, np.ascontiguousarray(g, dtype=np.int8), out)
    if end < 0:
        raise ValueError("infeasible drawing")
    return out[:end]


@njit(cache=True)
def _tree(z, bonds):
    n = len(z)
    order = np.random.permutation(n)
    cap = 4 - z
    g = np.zeros((n, n), np.int8)
    for k in range(bonds):
        if k < n - 1:
            u = order[k + 1]
            v = order[np.random.randint(k + 1)]
            while cap[v] == 0:
                v = order[np.random.randint(k + 1)]
        else:
            # Sample an admissible additional unit without rejection loops.
            u, v = -1, -1
            options = 0
            for i in range(n):
                if cap[i]:
                    for j in range(i):
                        if cap[j] and g[i, j] < 3:
                            options += 1
                            if np.random.randint(options) == 0:
                                u, v = i, j
            if options == 0:
                return g, False
        g[u, v] += 1
        g[v, u] += 1
        cap[u] -= 1
        cap[v] -= 1
    return g, True


@njit(cache=True)
def _walk(z, g, weights, steps, snapshots, learn):
    """In training retain geometric perturbation distances. In search retain a best state."""
    n = len(z)
    start, end = np.empty(2 * n, np.int32), np.empty(2 * n, np.int32)
    m = 0
    for i in range(n):
        for j in range(i):
            for _ in range(g[i, j]):
                start[m], end[m] = i, j
                m += 1
    out = np.empty(10 * n, np.int32)
    k = _codes(z, g, out)
    if k < 0:
        raise ValueError("invalid initial draw")
    best = g.copy()
    current = 0.0
    for i in range(k):
        current += weights[out[i]]
    top = current
    checkpoint, row, accepted = 1, 0, 0
    for step in range(1, steps + 1):
        p = np.random.randint(m)
        a, b = start[p], end[p]
        if np.random.randint(2):
            a, b = b, a
        q = np.random.randint(m)
        swap = q != p and np.random.randint(3) == 0
        c, d = start[q], end[q]
        if np.random.randint(2):
            c, d = d, c
        if swap:
            i, j = a, d
        else:
            i = a if np.random.randint(2) else np.random.randint(n)
            j = np.random.randint(n)
        changed = (
            i != j
            and (not swap or (c != b and c != a and d != b))
            and not ((i == a and j == b) or (i == b and j == a))
        )
        if changed:
            g[a, b] -= 1
            g[b, a] -= 1
            if swap:
                g[c, d] -= 1
                g[d, c] -= 1
                g[c, b] += 1
                g[b, c] += 1
            g[i, j] += 1
            g[j, i] += 1
            k = _codes(z, g, out)
            trial = 0.0
            if k > 0:
                for idx in range(k):
                    trial += weights[out[idx]]
            temperature = 1.5 - 1.4 * step / steps
            if k > 0 and (trial >= current or np.random.random() < np.exp((trial - current) / temperature)):
                current = trial
                start[p], end[p] = i, j
                if swap:
                    start[q], end[q] = c, b
                accepted += 1
                if current > top:
                    top = current
                    best[:, :] = g
            else:
                g[i, j] -= 1
                g[j, i] -= 1
                if swap:
                    g[c, b] -= 1
                    g[b, c] -= 1
                    g[c, d] += 1
                    g[d, c] += 1
                g[a, b] += 1
                g[b, a] += 1
        if learn and checkpoint == step:
            snapshots[row] = g
            checkpoint *= 2
            row += 1
    return best, accepted


@njit(cache=True)
def _perturb(z, g, seed):
    np.random.seed(seed)
    result = np.empty((7, len(z), len(z)), np.int8)
    result[0] = g
    _walk(z, g.copy(), np.zeros(WIDTH), 32, result[1:], True)
    return result


@njit(cache=True, nogil=True)
def _draw(z, bonds, weights, trajectories, steps, seed):
    np.random.seed(seed)
    n = len(z)
    start = np.empty((trajectories, n, n), np.int8)
    best = np.empty_like(start)
    found = accepted = attempts = 0
    for _ in range(trajectories):
        for _retry in range(32):
            g, ok = _tree(z, bonds)
            attempts += 1
            if ok:
                start[found] = g
                chosen, count = _walk(z, g, weights, steps, start[:0], False)
                best[found] = chosen
                accepted += count
                found += 1
                break
    return start[:found], best[:found], accepted, attempts


def draw(formula, weights, *, trajectories, steps, seed):
    """Return element types, paired starts and optima, accept count and init attempts."""
    if len(formula) != 4 or any(type(x) is not int or x < 0 for x in formula):
        raise ValueError("expected four C,H,N,O counts")
    c, h, n, o = formula
    if not 3 <= c + n + o <= MAX_N or not (trajectories > 0 and steps > 0):
        raise ValueError("inventory or budget")
    z = np.repeat(np.arange(3, dtype=np.int32), [c, n, o])
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if weights.shape != (WIDTH,) or not np.isfinite(weights).all():
        raise ValueError("invalid energy")
    total = 4 * c + 3 * n + 2 * o - h
    if total % 2 or total < 2 * (len(z) - 1):
        empty = np.empty((0, len(z), len(z)), np.int8)
        return z, empty, empty, 0, 0
    return z, *_draw(z, total // 2, weights, trajectories, steps, seed)
