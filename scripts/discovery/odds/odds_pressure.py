"""Independent analytical derivatives of the mixed odds utility on FIT menus.

The scalar calibration's two partitions send a formula-wide correction back
to each physical log likelihood. Work in double precision on complete rows.
Only the aggregate audit script knows which physical data are admissible.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

NAMES = ("ce", "rank", "sharp", "winner")


@njit(cache=True)
def _allocations(z, order, n, target):
    """Return gradients of the scaled negative utilities in the public arm order.

    Factor the nearest leakage exp(-r gap/2) out of both sides. It cancels
    from both threshold solving and the implicit derivative, even when it
    underflows. Newton steps on log leakage use the derivative already
    needed for the implicit gradient. No derivatives of the sort are used.
    """
    batch, width = z.shape
    result = np.zeros((3, batch, width), np.float64)
    q = np.empty(width, np.float64)
    sensitivity = np.empty(width, np.float64)
    for i in range(batch):
        count = n[i]
        y = target[i]
        for arm in range(2):
            r = 2 if arm == 0 else 4
            for k in range(1, min(count, 26)):
                a, b = z[i, order[i, k - 1]], z[i, order[i, k]]
                factor = math.exp(-0.5 * r * (a - b))
                for j in range(count):
                    v = z[i, order[i, j]]
                    q[j] = math.exp(r * ((a - v) if j < k else (v - b)))
                hi = math.log(count + 1)
                lo = -hi
                t = 0.0
                for _ in range(52):
                    up = math.exp(t)
                    down = 1.0 / up
                    x = dx = u = du = 0.0
                    for j in range(count):
                        s = q[j] * (up if j < k else down)
                        inv = 1.0 / (1.0 + factor * s)
                        leak = s * inv
                        sensitivity[j] = leak * inv
                        if j < k:
                            x += leak
                            dx += sensitivity[j]
                        else:
                            u += leak
                            du += sensitivity[j]
                    residual = math.log(x / u)
                    if abs(residual) < 1e-12:
                        break
                    if residual > 0:
                        hi = t
                    else:
                        lo = t
                    new = t - residual / (dx / x + du / u)
                    t = new if lo < new < hi else 0.5 * (lo + hi)
                else:
                    raise ValueError("unresolved odds boundary")
                d = (z[i, y] - a) + 0.5 * (a - b) - t / r
                v = -r * abs(d)
                prize = 1 / k - (1 / (k + 1) if k < 25 else 0.0)
                # The integral constant cancels against the derivative normalization.
                slope = 8 * prize * math.exp(v - d) / (1 + math.exp(v)) ** 2
                for j in range(count):
                    col = order[i, j]
                    result[arm, i, col] += slope * (sensitivity[j] / (dx + du) - (1.0 if col == y else 0.0))
                # Rank k=1 already has exactly the winner's stand-alone scaling.
                if arm == 0 and k == 1:
                    for j in range(count):
                        col = order[i, j]
                        result[2, i, col] = result[0, i, col]
    return result


def gradients(z, target):
    """Compute the signed final-score directions on reached rows only."""
    if (
        z.ndim != 2
        or z.dtype != np.float64
        or target.shape != (len(z),)
        or target.dtype.kind not in "iu"
        or (target < 0).any()
        or (target >= z.shape[1]).any()
        or not np.isfinite(z[np.arange(len(z)), target]).all()
        or not (np.isfinite(z) | np.isneginf(z)).all()
    ):
        raise ValueError("invalid reached targets or support")
    order = np.argsort(-z, axis=1)
    n = np.isfinite(z).sum(1)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ce = p.copy()
    ce[np.arange(len(z)), target] -= 1
    utilities = _allocations(z, order, n, target.astype(np.int64, copy=False))
    return p, dict(zip(NAMES, (ce, *utilities), strict=True))


class Formula:
    """A ragged reduction within each owner's composition, including scattered padding."""

    def __init__(self, groups):
        self.valid = groups >= 0
        if groups.ndim != 2 or not self.valid.any(1).all():
            raise ValueError("empty menu")
        i, j = np.nonzero(self.valid)
        order = np.lexsort((groups[i, j], i))
        i, j = i[order], j[order]
        g = groups[i, j]
        self.sorted = i, j
        self.starts = np.r_[0, np.flatnonzero((i[:-1] != i[1:]) | (g[:-1] != g[1:])) + 1]
        self.ids = np.zeros(groups.shape, np.int32)
        lengths = np.diff(np.r_[self.starts, len(i)])
        self.ids[i, j] = np.repeat(np.arange(len(lengths)), lengths)

    def total(self, x):
        s = np.add.reduceat(x[self.sorted], self.starts)
        return np.where(self.valid, s[self.ids], 0.0)

    def softmax(self, x):
        mx = np.maximum.reduceat(x[self.sorted], self.starts)
        v = np.exp(np.where(self.valid, x - mx[self.ids], -np.inf))
        return v / np.where(self.valid, self.total(v), 1.0)

    def logsumexp(self, x):
        s = np.logaddexp.reduceat(x[self.sorted], self.starts)
        return s[self.ids]

    def correction(self, prior, physical, native, a, b):
        combined = prior + physical
        return self.softmax(combined - b * native) - self.softmax(combined - a * native)

    def physical_gradient(self, gradient, correction):
        # For each formula, every output logit sees the same difference
        # of log partitions. Sum the cotangents before multiplying.
        return gradient + self.total(gradient) * correction


def ratio(family, numerator, denominator):
    """Family-clustered delta-method interval, conditional on fixed physical predictions."""
    n = np.asarray(numerator, dtype=np.float64)
    d = np.broadcast_to(np.asarray(denominator, dtype=np.float64), n.shape)
    if family.shape != n.shape or (d < 0).any() or not np.isfinite(n + d).all():
        raise ValueError("invalid aggregate")
    if not d.sum():
        return dict(value=None, ci95=None, se=None)
    value = n.sum() / d.sum()
    keys, group = np.unique(family, return_inverse=True)
    residual = np.bincount(group, weights=(n - value * d) / d.sum())
    if len(keys) < 2 or not residual.any():
        return dict(value=float(value), ci95=None, se=None)
    se = math.sqrt(len(keys) / (len(keys) - 1) * (residual @ residual))
    return dict(value=float(value), ci95=[float(value - 1.96 * se), float(value + 1.96 * se)], se=se)
