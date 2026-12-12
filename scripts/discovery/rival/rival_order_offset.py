"""Likelihood corrections to Direct pair margins, with independent inner offsets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from scripts.discovery import choice_model, origin_density, rival_order

ARMS = {"offset": slice(None), "native": slice(0, 2), "free": slice(2, 4)}
CHANNELS = ("native", "free")


@dataclass(frozen=True)
class Rivals:
    owner: np.ndarray
    left: np.ndarray
    right: np.ndarray
    x: np.ndarray

    def take(self, mask):
        return Rivals(self.owner, self.left[mask], self.right[mask], self.x[mask])


def build(menu, tape):
    """Only N and F. Pair differences match the generated subset of 37842."""
    owner, start = menu.owner, menu.start
    n = len(owner)
    length = np.asarray(tape["length"])
    require(
        start.ndim == 1
        and len(start)
        and start[0] == 0
        and start[-1] < n
        and start.dtype.kind in "iu"
        and (start[1:] > start[:-1]).all()
        and length.dtype.kind in "iu"
        and length.shape == (n,)
        and (length >= 0).all()
        and menu.fallback.shape == owner.shape
        and not np.isinf(menu.fallback).any(),
        "incompatible evidence",
    )
    count = np.diff(np.r_[start.astype(np.int64), n])
    require(np.array_equal(owner, np.repeat(np.arange(len(count)), count)), "inconsistent owner order")
    degree = count.cumsum()[owner] - np.arange(1, n + 1)
    left = np.repeat(np.arange(n), degree)
    right = left + 1 + np.arange(len(left)) - (degree.cumsum() - degree)[left]
    require((left < right).all() and np.array_equal(owner[left], owner[right]), "cross-owner edges")
    live = length > 0
    available = live & np.isnan(menu.fallback)
    valid = available[left] & available[right]
    x = np.zeros((len(left), 4))
    for j, name in enumerate(CHANNELS):
        source = np.asarray(tape[name], dtype=float)
        require(
            source.shape == (n,)
            and np.isfinite(source[live]).all()
            and (source[live] <= 0).all()
            and np.isnan(source[~live]).all(),
            "invalid spectrum score",
        )
        for col, score, scale in ((2 * j, source, 1.0), (2 * j + 1, source / np.maximum(1, length), 0.05)):
            x[:, col] = 0.5 * np.arcsinh(np.where(valid, score[left] - score[right], 0.0) / scale)
    require(np.isfinite(x).all(), "nonfinite correction")
    return Rivals(owner, left, right, x)


def objective(beta, x, offset, first, index):
    """Negative log subprobability of truth against all rivals, plus unit precision."""
    z = -(offset + x @ beta)
    peak = np.maximum(np.maximum.reduceat(z, first), 0.0)
    u = np.exp(z - peak[index])
    denom = np.exp(-peak) + np.add.reduceat(u, first)
    return (peak + np.log(denom)).sum() + 0.5 * (beta @ beta), beta - x.T @ (u / denom[index])


def estimate(rivals, offsets, labels, eligible, arms):
    """One contest per represented training target. A missing measurement has zero gradient."""
    from scipy.optimize import minimize

    rows = rivals.owner[rivals.left]
    use = eligible[rows] & (labels[rivals.left] | labels[rivals.right])
    left, right = rivals.left[use], rivals.right[use]
    x = rivals.x[use]
    orient = np.where(labels[left], 1.0, -1.0)
    x *= orient[:, None]
    baseline = orient * (offsets[left] - offsets[right])
    require(np.isfinite(baseline).all(), "training offset unavailable")
    first = np.flatnonzero(np.r_[True, np.diff(rows[use]) != 0]) if len(x) else np.empty(0, int)
    index = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(x)]))
    informative = int(np.logical_or.reduceat((x != 0).any(1), first).sum())
    params = {}
    for name, arm in arms.items():
        data = np.ascontiguousarray(x[:, arm])
        start = np.zeros(data.shape[1])
        if not data.any():
            params[name] = start
            continue
        fit = minimize(
            objective,
            start,
            jac=True,
            args=(data, baseline, first, index),
            method="L-BFGS-B",
            bounds=[(0.0, None)] * len(start),
            options={"ftol": 1.0e-12},
        )
        require(fit.success and np.isfinite(fit.x).all(), f"offset correction failed: {fit.message}")
        params[name] = fit.x
    return params, informative


def predict(rivals, direct, corrections):
    """No labels. All evidence acts through the denominator for that specific candidate."""
    left, right, n = rivals.left, rivals.right, len(direct)
    require(
        direct.shape == rivals.owner.shape
        and np.isfinite(direct).all()
        and corrections.shape == (len(left),)
        and np.isfinite(corrections).all(),
        "invalid projection",
    )
    base = direct[left] - direct[right]
    original = rival_order.log_strength(n, left, right, base)
    updated = rival_order.log_strength(n, left, right, base + corrections)
    return direct + (updated - original), original, updated


def inner_offsets(menu, truth, family, inner, train, cache):
    """Fit on strict subsets of the already purged outer training population."""
    offsets = np.full(len(truth), np.nan)
    counts = np.diff(np.r_[menu.start, len(truth)])
    details = {}
    for k in np.unique(inner[train]):
        learn, receive, roles = origin_density._partition(family, inner, train, k)
        require(not (learn & ~train).any() and not (receive & ~train).any(), "inner split escaped")
        slot = learn[menu.owner]
        y = truth[slot]
        key = (learn.tobytes(), y.tobytes())
        if key not in cache:
            cache[key] = choice_model.fit(
                menu.x["direct"][slot],
                menu.outside["direct"][learn],
                origin_density._starts(counts, learn),
                y,
            )
        deliver = receive[menu.owner]
        require(np.isnan(offsets[deliver]).all(), "duplicate inner delivery")
        offsets[deliver] = origin_density._direct(menu, deliver, cache[key])
        details[str(k)] = roles
    require(np.array_equal(np.isfinite(offsets), train[menu.owner]), "inner support mismatch")
    return offsets, details


def crossfit(menu, rivals, generated, direct, truth, family, inner, axis, active, frozen=None):
    """Only the exact outer Direct score is used on receivers. No outer price enters a fit."""
    require(
        family.shape == inner.shape == axis.shape == active.shape == menu.start.shape
        and active.dtype == bool
        and active.any()
        and not np.isin(family[~active], family[active]).any()
        and direct.shape == truth.shape == menu.owner.shape
        and np.isfinite(direct).all()
        and truth.dtype == bool
        and (np.add.reduceat(truth.astype(int), menu.start) <= 1).all()
        and np.array_equal(rivals.owner, menu.owner)
        and np.array_equal(generated.owner, menu.owner),
        "invalid held split",
    )
    all_arms = ((rivals, ARMS), (generated, {"gen": slice(None)}))
    output = {k: direct.copy() for k in (*ARMS, "gen")}
    strength = {k: np.zeros(len(direct)) for k in (*output, "base", "gen_base")}
    report, cache = {}, {}
    for key in np.unique(axis[active]):
        train, held, outer = origin_density._partition(family, axis, active, key)
        rows = held[menu.owner]
        offsets, inner_roles = inner_offsets(menu, truth, family, inner, train, cache)
        if frozen is not None:
            roles = frozen[str(key)]
            require(roles["outer"] == outer and roles["inner"] == inner_roles, "different offset partition")
        weights = {}
        for pair, arms in all_arms:
            params, cases = estimate(pair, offsets, truth, train, arms)
            test = pair.take(held[menu.owner[pair.left]])
            for name, arm in arms.items():
                correction = test.x[:, arm] @ params[name]
                projected, old, current = predict(test, direct, correction)
                output[name][rows] = projected[rows]
                strength[name][rows] = current[rows]
                strength["gen_base" if name == "gen" else "base"][rows] = old[rows]
                weights[name] = dict(coefficients=params[name].tolist(), informative=cases)
        report[str(key)] = dict(outer=outer, inner=inner_roles, weights=weights)
    return output, strength, report
