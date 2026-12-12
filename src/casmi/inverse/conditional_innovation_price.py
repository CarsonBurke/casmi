"""Serve the conditional inverse correction on complete, restored physical offers."""

from __future__ import annotations

import numpy as np


def _normalizer(x, start, length):
    return np.repeat(np.logaddexp.reduceat(x, start), length)


def _conditional(prior, native, effect, start, length, sigma):
    """Ragged, same-formula only. Process similar widths together to bound scratch."""
    result = native.copy()
    for bound in range(1, int(length.max()).bit_length() + 1):
        hi = 1 << bound
        ids = np.flatnonzero((length > hi // 2) & (length <= hi))
        if not len(ids):
            continue
        col = np.arange(int(length[ids].max()))
        chunk = max(1, (1 << 19) // len(col) ** 2)
        for first in range(0, len(ids), chunk):
            keep = ids[first : first + chunk]
            active = col[None, :] < length[keep, None]
            rows = np.where(active, start[keep, None] + col[None, :], 0)
            d = effect[rows]
            density = (d[:, :, None] - d[:, None, :]) / sigma
            joint = np.where(active, prior[rows], -np.inf)[:, None, :] - 0.5 * np.square(density)
            margin = np.logaddexp.reduce(joint, -1) - np.logaddexp.reduce(
                joint - native[rows][:, None, :], -1
            )
            result[rows[active]] = margin[active]
    return result


def price(groups, native, prior, physical, calibration):
    """Return FP64 scores, zero on padding. Prior includes weighted native."""
    if (
        groups.ndim != 2
        or groups.shape != native.shape
        or groups.shape != prior.shape
        or groups.shape != physical.shape
        or groups.dtype.kind != "i"
        or np.any(groups < -1)
    ):
        raise ValueError("misaligned owner or composition")
    a, b, sigma = map(float, calibration)
    if not (0 <= a <= 1 and 0 <= b <= 1 and 0 <= sigma <= 21):
        raise ValueError("invalid inverse correction")
    result = np.zeros(groups.shape, dtype=np.float64)
    row, col = np.nonzero(groups >= 0)
    if not len(row):
        return result
    order = np.lexsort((groups[row, col], row))
    row, col = row[order], col[order]
    g = groups[row, col]
    start = np.r_[0, 1 + np.flatnonzero((row[:-1] != row[1:]) | (g[:-1] != g[1:]))]
    length = np.diff(np.r_[start, len(row)])
    u, p, d = (x[row, col].astype(np.float64, copy=False) for x in (native, prior, physical))
    if not all(np.isfinite(x).all() for x in (u, p, d)):
        raise ValueError("nonfinite offer")
    total = p + d
    if a == b and sigma == 0:
        adjusted = total - b * u
    else:
        common = _conditional(p, u, d, start, length, sigma) if sigma else u
        within = total - a * common
        shifted = total - b * u
        delta = _normalizer(shifted, start, length) - _normalizer(within, start, length)
        adjusted = within + delta
        singleton = start[length == 1]
        adjusted[singleton] = shifted[singleton]
    result[row, col] = adjusted
    return result
