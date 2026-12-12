"""Local retrieval sensitivity at a fixed scalar reader and fixed competitors."""

from __future__ import annotations

import numpy as np

from scripts.discovery.refit_model_data import require


def moments(scores, native, target, keep):
    """Conditional NLL slope and curvature for adding d × native."""
    i = np.arange(len(target))
    require(keep[i, target].all(), "missing answer in conditional probability")
    gaps = np.where(keep, scores - scores[i, target, None], -np.inf)
    loss = np.logaddexp.reduce(gaps, axis=1)
    probability = np.exp(gaps - loss[:, None])
    difference = native - native[i, target, None]
    mean = np.sum(probability * difference, axis=1)
    variance = np.sum(probability * np.square(difference - mean[:, None]), axis=1)
    require(np.isfinite(loss + mean + variance).all(), "invalid conditional moments")
    return loss, mean, variance


def intervals(family, values, use, *, draws=8192):
    """Simultaneous family max-t intervals for conditional means.

    The denominators differ by subset. Keep them paired by reweighting both
    numerators and denominators with the same family multiplicities.
    """
    _, index = np.unique(family, return_inverse=True)
    groups = len(np.unique(index))
    require(groups >= 2 and values.shape == use.shape, "invalid conditional bootstrap")
    numer = np.column_stack([np.bincount(index, x) for x in np.where(use, values, 0.0).T])
    denom = np.column_stack([np.bincount(index, x) for x in use.T])
    point = numer.sum(0) / denom.sum(0)
    sample = np.empty((draws, len(point)))
    state = np.random.default_rng(38015)
    for first in range(0, draws, 64):
        n = min(draws - first, 64)
        indices = state.integers(groups, size=(n, groups)) + np.arange(n)[:, None] * groups
        weight = np.bincount(indices.ravel(), minlength=n * groups).reshape(n, groups).astype(float)
        count = weight @ denom
        sample[first : first + n] = (weight @ numer) / np.where(count > 0, count, np.nan)
    sample = sample[np.isfinite(sample).all(axis=1)]
    require(len(sample) >= 0.99 * draws, "conditional bootstrap undefined too often")
    scale = sample.std(axis=0, ddof=1)
    z = np.divide(abs(sample - point), scale, out=np.zeros_like(sample), where=scale > 1.0e-14)
    radius = np.quantile(z.max(1), 0.95) * scale
    return np.column_stack((point - radius, point + radius)), len(sample)


def audit(m, scores, classes, physical, slot, family, *, draws=8192):
    hit = np.flatnonzero(slot < m.sid.shape[1])
    t = slot[hit]
    i = np.arange(len(t))
    signed = family[hit]
    z = scores[hit]
    u = m.weighted[hit]
    change = physical[hit].astype(float) - physical[hit, t, None].astype(float)
    same = m.valid[hit] & (m.groups[hit] == m.groups[hit, t, None])
    support = same & (classes[hit] == classes[hit, t, None])
    answer = np.arange(same.shape[1])[None, :] == t[:, None]
    eligible = support & ~answer
    strongest = np.where(eligible, z, -np.inf).argmax(1)
    pair = answer.copy()
    pair[i, strongest] |= eligible.any(1)
    masks = {
        "formula": same,
        "support": support,
        "physical": same & (change == 0),
        "both": support & (change == 0),
        "unequal": support & ((change != 0) | answer),
        "resolved": support & ((np.abs(change) > 1e-5) | answer),
        "strongest": pair,
    }
    result = {}
    selected = {}
    for k, mask in masks.items():
        use = mask.sum(1) > 1
        loss, slope, curvature = moments(z, u, t, mask)
        families = len(np.unique(signed[use]))
        row = dict(n=int(use.sum()), families=families)
        if use.any():
            row.update(
                loss=float(loss[use].mean()),
                slope=float(slope[use].mean()),
                curvature=float(curvature[use].mean()),
            )
        if families >= 10:
            selected[k] = (use, slope)
        result[k] = row
    if selected:
        use, values = map(np.column_stack, zip(*selected.values(), strict=True))
        limits, finite = intervals(signed, values, use, draws=draws)
        for k, limit in zip(selected, limits, strict=True):
            result[k].update(simultaneous95=limit.tolist(), draws=finite)
    return result
