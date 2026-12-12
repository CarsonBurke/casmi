"""Empirical upper bounds for confidence-sensitive ion challenges. Never produces a fitted arm."""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require


def breakpoints(gap, ion, value):
    """Disjoint slot swaps. Equal breakpoints must enter the curve as a block."""
    require((gap > 0).all() and np.isfinite([gap, ion, value]).all(), "invalid challenger")
    rows = np.flatnonzero(ion < 0)
    ratio = gap[rows] / -ion[rows]
    order = np.argsort(ratio, kind="stable")
    ratio = ratio[order]
    # Include the direct score as the first point. At b exactly equal to
    # a breakpoint the affected slots still belong to the incumbent.
    pos = np.flatnonzero(np.r_[True, np.diff(ratio) != 0]) if len(rows) else np.empty(0, int)
    end = np.r_[pos, len(rows)]
    u = value[rows[order]]
    return ratio[pos], end, u, np.r_[0.0, np.cumsum(u)][end]


def linear(gap, ion, value):
    points, end, delta, curve = breakpoints(gap, ion, value)
    best = int(curve.argmax())
    use = delta[: end[best]]
    return {
        "boundaries": len(points),
        "max_gain": float(curve[best]),
        "min_gain": float(curve.min()),
        "unconditional": float(curve[-1]),
        "flips": len(use),
        "recover": int((use > 0).sum()),
        "harm": int((use < 0).sum()),
        "recovered": float(use[use > 0].sum()),
        "lost": float(-use[use < 0].sum()),
        "lower_exclusive": float(points[best - 1]) if best else None,
        "upper_inclusive": float(points[best]) if best < len(points) else None,
    }


def monotone(gap, ion, value):
    """Maximum utility when stronger incumbents can require stronger contrary evidence.

    At each unique gap, j is the smallest opposing magnitude that would
    justify a swap. j must be nondecreasing as we traverse increasing gaps.
    Equal evidence and gap must receive the same decision. The last column
    allows abstention. Zero utility can be dropped because the policy can
    always be extended to the full set of gaps.
    """
    relevant = (ion < 0) & (value != 0)
    if not relevant.any():
        return 0.0
    gx, i = np.unique(gap[relevant], return_inverse=True)
    mx, j = np.unique(-ion[relevant], return_inverse=True)
    rewards = np.zeros((len(gx), len(mx) + 1))
    np.add.at(rewards, (i, j), value[relevant])
    scores = np.zeros(rewards.shape[1])
    for row in rewards:
        scores = row[::-1].cumsum()[::-1] + np.maximum.accumulate(scores)
    return float(scores.max())


def shuffled(gap, ion, value, generated, draws=1024):
    """Label-independent block shuffle. A search stress, not a significance test."""
    groups = []
    for channel in np.unique(generated):
        index = np.flatnonzero(generated == channel)
        bins = np.searchsorted(np.quantile(gap[index], [0.25, 0.5, 0.75]), gap[index])
        groups.extend(index[bins == b] for b in np.unique(bins))
    rng = np.random.default_rng(20261211)
    best = np.zeros(draws)
    z = np.empty_like(ion)
    for i in range(draws):
        for group in groups:
            z[group] = rng.permutation(ion[group])
        best[i] = breakpoints(gap, z, value)[3].max()
    observed = breakpoints(gap, ion, value)[3].max()
    return {
        "draws": draws,
        "group_sizes": [len(g) for g in groups],
        "median": float(np.median(best)),
        "upper95": float(np.quantile(best, 0.95)),
        "at_least_observed": float((best >= observed - 1e-12).mean()),
    }
