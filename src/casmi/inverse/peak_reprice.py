"""Normalize an isomer residual after resolving aliases on the final formula support."""

import numpy as np


def reprice(scores, group, delta):
    if scores.shape != group.shape or scores.shape != delta.shape or scores.ndim != 2:
        raise ValueError("misaligned residual")
    live = np.isfinite(scores)
    if (group[live] < 0).any() or not np.isfinite(delta[live]).all() or not np.isneginf(scores[~live]).all():
        raise ValueError("invalid external support")
    out = scores.astype(float, copy=True)
    row, col = np.nonzero(live)
    if not len(row):
        return out
    order = np.lexsort((group[row, col], row))
    row, col = row[order], col[order]
    g = group[row, col]
    start = np.r_[0, 1 + np.flatnonzero((row[1:] != row[:-1]) | (g[1:] != g[:-1]))]
    length = np.diff(np.r_[start, len(row)])
    before = out[row, col]
    new = before + delta[row, col]
    prior = np.logaddexp.reduceat(before, start)
    posterior = np.logaddexp.reduceat(new, start)
    corrected = new + np.repeat(prior - posterior, length)
    constant = np.maximum.reduceat(delta[row, col], start) == np.minimum.reduceat(delta[row, col], start)
    out[row, col] = np.where(np.repeat(constant, length), before, corrected)
    if not np.allclose(np.logaddexp.reduceat(out[row, col], start), prior, atol=2e-11, rtol=0):
        raise ArithmeticError("changed formula mass")
    return out
