"""Forecast signed log ion heights from structural paths, with no intensity inputs.

The fit sees matched targets. The decision takes two graphs at a single
measurement, and reads its intensities only after forecasting both heights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONTEXT = (0, 1, 2, 3, 6, 7)
LOCAL = 60 + 54 + 3 + 3 * len(CONTEXT)
WIDTH = LOCAL + 40


def design(path, edit, context):
    """An even midpoint and odd contrast under graph exchange.

    Each depth contains log1p path count, mass fit and 18 log1p sums.
    Separate average chemistry from multiplicity. No linked intensities,
    mass-loss series, count of measured peaks or library features enter.
    """
    n = len(path)
    depth = path.reshape(n, 2, 3, 20)
    count = np.expm1(depth[..., 0])
    present = count > 0
    den = np.where(present, count, 1)
    means = np.expm1(depth[..., 2:]) / den[..., None]
    local = present[..., None] * context[:, None, None, :]
    edit_den = np.concatenate(
        (np.repeat(den, 6, axis=-1), np.repeat(count.sum(-1, keepdims=True), 2, -1)), -1
    )
    rates = np.expm1(edit) / np.where(edit_den > 0, edit_den, 1)
    z = np.concatenate(
        (path, means.reshape(n, 2, 54), present, local.reshape(n, 2, 18), edit, rates),
        axis=2,
    )
    average = np.column_stack((context, (z[:, 0] + z[:, 1]) * 0.5))
    return average, z[:, 0] - z[:, 1]


def center(values, owner):
    """Within-scan centering. Independent reductions avoid leaking a preceding large scan."""
    start = np.r_[0, 1 + np.flatnonzero(np.diff(owner))]
    lengths = np.diff(np.r_[start, len(owner)])
    shape = (-1,) + (1,) * (values.ndim - 1)
    means = np.add.reduceat(values, start, axis=0) / lengths.reshape(shape)
    return values - np.repeat(means, lengths, axis=0)


@dataclass(frozen=True)
class Observations:
    off: np.ndarray
    path: np.ndarray
    edit: np.ndarray
    q: np.ndarray

    def batches(self, scans, eligible=None):
        """Process complete queries in bounded memory. Only fitting restricts rows by label availability."""
        for lo in range(0, len(scans), 512):
            ids = scans[lo : lo + 512]
            length = self.off[ids + 1] - self.off[ids]
            owner = np.repeat(np.arange(len(ids)), length)
            row = (self.off[ids] - np.cumsum(length) + length)[owner] + np.arange(len(owner))
            if eligible is not None:
                keep = eligible[row]
                row, owner = row[keep], owner[keep]
            keep = (self.path[row, :, :60:20] > 0).any(-1).all(-1)
            row, owner = row[keep], owner[keep]
            if not len(row):
                continue
            mid, gap = design(
                self.path[row, :, :60].astype(float),
                self.edit[row, :, :20].astype(float),
                self.q[row][:, CONTEXT].astype(float),
            )
            # q[:,4] is log of the normalized square-root weight divided by four.
            # Its unknown query-specific denominator vanishes after centering.
            height = self.q[row, 4].astype(float) * 8
            yield lo, ids, owner, row, mid, gap, height


class Moments:
    """One pass over the active rows supplies nested regressions and sign controls."""

    def __init__(self, width):
        self.gram = np.zeros((width, width))
        self.xy = np.zeros((width, 2))
        self.yy = self.weight = 0.0

    def add(self, x, y, w, flip):
        wx = x * w[:, None]
        self.gram += x.T @ wx
        self.xy += wx.T @ np.column_stack((y, y * flip))
        self.yy += w @ (y * y)
        self.weight += w.sum()

    def solve(self, width, *, sham=False):
        gram, rhs = self.gram[:width, :width], self.xy[:width, int(sham)]
        energy = gram.diagonal()
        penalty = np.diag(np.where(energy > 0, 0.01 * energy, 1.0))
        coef = np.linalg.solve(gram + penalty, rhs)
        mse = (self.yy + coef @ (gram @ coef - 2 * rhs)) / self.weight
        return coef, mse


@dataclass(frozen=True)
class Forecast:
    mid: np.ndarray
    gap: np.ndarray
    variance: float


def fit(data, fit_pairs, valid, ratio):
    """Estimate heights only on measured, mutually supported training ions."""
    if fit_pairs.dtype != bool or valid.dtype != bool or len(data.off) != 2 * len(fit_pairs) + 1:
        raise ValueError("Expected paired scan offsets and boolean masks")
    fit_rows = np.repeat(np.repeat(fit_pairs, 2), np.diff(data.off))
    if valid.shape != fit_rows.shape or ratio.shape != valid.shape or np.any(valid & ~fit_rows):
        raise ValueError("Target mask escaped the fitting partition")
    if not np.isfinite(ratio).all() or ratio[~valid].any():
        raise ValueError("Nonfinite or unmasked intensity target")
    midpoint = Moments(WIDTH + len(CONTEXT))
    contrast = Moments(WIDTH)
    # Both acquisitions of a pair receive the same sham reversal.
    flip = np.random.default_rng(936).choice([-1, 1], len(fit_pairs))
    counts = dict(ions=0, scans=0)
    for _, ids, owner, row, mid, gap, height in data.batches(np.flatnonzero(np.repeat(fit_pairs, 2)), valid):
        scan = ids[owner]
        relative = ratio[row].astype(float)
        weight = 1.0 / np.bincount(owner)[owner]
        signed = relative * (1 - 2 * (scan % 2))
        midpoint.add(center(mid, owner), center(height - 0.5 * relative, owner), weight, 1)
        contrast.add(gap, signed, weight, flip[scan // 2])
        counts["ions"] += len(row)
        counts["scans"] += int(np.count_nonzero(np.bincount(owner)))
    if not counts["scans"]:
        raise ValueError("Empty forecast support")
    models = {}
    for name, width in (("full", WIDTH), ("local", LOCAL), ("sham", WIDTH)):
        m, vm = midpoint.solve(width + len(CONTEXT))
        d, vd = contrast.solve(width, sham=name == "sham")
        variance = vm + 0.25 * vd
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("Degenerate forecast variance")
        models[name] = Forecast(m, d, variance)
    return models, counts


def predict(data, scans, models):
    """Independent X-minus-Y scores, without pair identity or target columns."""
    scores = {name: np.zeros(len(scans)) for name in (*models, "flat", "no_midpoint")}
    for lo, ids, owner, _, mid, gap, height in data.batches(scans):
        observed = center(height, owner)
        count = np.bincount(owner, minlength=len(ids)).clip(min=1)
        votes = {}
        for name, model in models.items():
            d = (gap[:, : len(model.gap)] @ model.gap) / model.variance
            m = center(mid[:, : len(model.mid)] @ model.mid, owner)
            votes[name] = d * (observed - m)
            if name == "full":
                votes["flat"] = -d * m
                votes["no_midpoint"] = d * observed
        for name, vote in votes.items():
            scores[name][lo : lo + len(ids)] = np.bincount(owner, weights=vote, minlength=len(ids)) / count
    if not all(np.isfinite(value).all() for value in scores.values()):
        raise ValueError("Nonfinite prediction")
    return scores
