"""Select new physical measurements by the contrasts they resolve.

Each call consumes one already issued, active slate. Slots index columns of
the supplied observations. Every candidate sees the same slots. The block
has no fitted parameters or dependence on labels, source or acquisition ID.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np


def probability(logits, temperature=1.0):
    """A weighting policy on the slate, with no calibration assumption."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected nonempty vector of finite logits")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    with np.errstate(over="ignore", under="ignore"):
        p = np.exp((x - x.max()) / temperature)
    return p / p.sum()


def classes(groups, channels):
    """Exact same-formula signatures. One byte per occurrence, zero to three."""
    key = np.ascontiguousarray(groups, dtype=np.int64).view(np.uint8).reshape(len(groups), 8)
    raw = np.column_stack((key, channels))
    packed = raw.view(np.dtype((np.void, raw.shape[1]))).ravel()
    return np.unique(packed, return_inverse=True)[1]


def _measure(matrix, n):
    if matrix.ndim != 2 or len(matrix) != n or matrix.dtype != np.uint8 or matrix.max(initial=0) > 3:
        raise ValueError("expected K by M uint8 K1/K2 presence")
    return np.ascontiguousarray(matrix)


@nb.njit(cache=True)
def _contrast(groups, prob, rows, events):
    """Per mark sum of p_i p_j over disagreeing pairs. Linear in input size."""
    width = events.shape[1]
    bucket = np.empty((4, width), np.float64)
    out = np.zeros(width, np.float64)
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows) and groups[rows[start]] == groups[rows[end]]:
            end += 1
        if end > start + 1:
            bucket.fill(0.0)
            for t in range(start, end):
                i = rows[t]
                for col in range(width):
                    bucket[events[i, col], col] += prob[i]
            for col in range(width):
                a, b = bucket[0, col], bucket[1, col]
                c, d = bucket[2, col], bucket[3, col]
                out[col] += (a + b) * (c + d) + a * b + c * d
        start = end
    return out


@nb.njit(cache=True)
def _order(i, j, mass, left, right, paired, priority, cap):
    """Resolve prior ties first, spending any remaining slots on strong marginal contrasts."""
    n = len(priority)
    order = np.empty(cap, np.int64)
    used = np.zeros(n, np.bool_)
    gain = np.zeros(n, np.float64)
    count = np.zeros(n, np.int64)
    refinements = 0
    # The compressed list contains only pairs still tied after all selected slots.
    remaining = np.arange(len(i))
    size = len(i)
    while size and refinements < cap:
        gain.fill(0.0)
        count.fill(0)
        for t in range(size):
            idx = remaining[t]
            a, b = i[idx], j[idx]
            for col in range(n):
                if left[a, col] != left[b, col] or paired and right[a, col] != right[b, col]:
                    gain[col] += mass[idx]
                    count[col] += 1
        best = -1
        for col in priority:
            if count[col] and (
                best == -1 or gain[col] > gain[best] or gain[col] == gain[best] and count[col] > count[best]
            ):
                best = col
        if best < 0:
            break
        order[refinements] = best
        used[best] = True
        refinements += 1
        unresolved = 0
        for t in range(size):
            idx = remaining[t]
            a, b = i[idx], j[idx]
            if left[a, best] == left[b, best] and (not paired or right[a, best] == right[b, best]):
                remaining[unresolved] = idx
                unresolved += 1
        size = unresolved
    stop = refinements
    for col in priority:
        if stop == cap:
            break
        if not used[col]:
            order[stop] = col
            stop += 1
    return order, refinements


@dataclass(frozen=True, slots=True, eq=False)
class Choice:
    order: np.ndarray
    refinements: int
    left: np.ndarray
    right: np.ndarray | None


class Slate:
    """A common prefix, formula assignment and fixed probability for each candidate."""

    def __init__(self, groups, prefix, prob):
        n = len(groups)
        p = np.asarray(prob, dtype=np.float64)
        if groups.shape != (n,) or not n or groups.dtype.kind not in "iu" or np.any(groups < 0):
            raise ValueError("invalid active formulas")
        if p.shape != (n,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1):
            raise ValueError("invalid slate weights")
        self.groups = np.asarray(groups, dtype=np.int64)
        self.prob = p
        self.rows = np.lexsort((p, groups))
        self.prefix = classes(self.groups, _measure(prefix, n))
        i, j = np.triu_indices(n, 1)
        self.i = i[self.groups[i] == self.groups[j]]
        self.j = j[self.groups[i] == self.groups[j]]
        self.mass = p[self.i] * p[self.j]
        self.tie = self.prefix[self.i] == self.prefix[self.j]
        self._unresolved = self.i[self.tie], self.j[self.tie], self.mass[self.tie]

    def choose(self, position, events, budget, *, shadow=None):
        """Choose column indices. The two inputs to paired selection are unordered.

        position is a unique physical occurrence address used only for stable tie
        resolution. Use scores independent of side tags, and a common eligibility
        mask, before calling. Selection invariance is necessary for an unbiased
        paired contrast. It cannot establish conditional exchangeability.
        """
        left = _measure(events, len(self.groups))
        m = left.shape[1]
        if (
            position.shape != (m,)
            or position.dtype.kind not in "iu"
            or np.any(position < 0)
            or len(np.unique(position)) != m
        ):
            raise ValueError("expected distinct physical occurrence addresses")
        if not isinstance(budget, (int, np.integer)) or budget < 0:
            raise ValueError("invalid measurement budget")
        right = left if shadow is None else _measure(shadow, len(self.groups))
        if right.shape != left.shape:
            raise ValueError("misaligned physical controls")
        a = _contrast(self.groups, self.prob, self.rows, left)
        b = None if shadow is None else _contrast(self.groups, self.prob, self.rows, right)
        priority = np.lexsort((position, -(a if b is None else a + b)))
        take, k = _order(*self._unresolved, left, right, b is not None, priority, min(int(budget), m))
        return Choice(take, k, a, b)
