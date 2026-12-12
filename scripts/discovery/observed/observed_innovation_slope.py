"""Local sensitivity of the restored conditional reader at fixed calibration."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

from scripts.discovery import observed_innovation_prices as trial
from scripts.discovery.refit_model_data import require

THRESHOLD = 1e-9


def slopes(prior, native, physical, adjusted, coeff):
    """B x K arrays of dense same-formula alternatives with no padding.

    The returned pair slope [b,i,j] is the derivative of adjusted[i] minus
    adjusted[j] when increasing physical[i] and keeping all other inputs fixed.
    """
    a, b, sigma = coeff
    require(
        prior.shape == native.shape == physical.shape == adjusted.shape and prior.ndim == 2 and sigma > 0,
        "invalid slope geometry",
    )
    difference = physical[:, None, :] - physical[:, :, None]
    active = prior[:, None, :] - 0.5 * (difference / sigma) ** 2
    first = softmax(active, axis=-1)
    second = softmax(active - native[:, None, :], axis=-1)
    # Contribution of query-center motion goes on the diagonal. All kernel
    # source motions enter with opposite sign.
    h = ((a / sigma**2) * (first - second)) * difference
    idx = np.arange(prior.shape[1])
    own = 1 - h.sum(2)
    h[:, idx, idx] = own
    conditional = own - np.einsum("bi,bij->bj", softmax(adjusted, axis=1), h)
    restored = conditional + softmax(prior + physical - b * native, axis=1)
    pair = own[:, :, None] - h.swapaxes(1, 2)
    return pair, conditional, restored


def diagnose(m, prices, coeff):
    value = prices["conditional"]
    physical = prices["conditional_off"] - m.scores
    grouped = trial.native.FixedGroups(m.groups, value)
    first = grouped.r[grouped.starts]
    leader = np.where(m.valid, value, -np.inf).argmax(1)
    threshold = THRESHOLD
    any_negative = np.zeros(len(m.valid), bool)
    top_compare = np.zeros_like(any_negative)
    counts = dict(
        candidates=0,
        pairs=0,
        negative_pairs=0,
        violating_candidates=0,
        negative_conditional=0,
        negative_restored=0,
        negative_leader_restored=0,
        leader_pairs=0,
        negative_leader_pairs=0,
        owners_priced=int(m.valid.any(1).sum()),
    )
    worst = dict(pair=1.0, conditional=1.0, restored=1.0)
    for width in np.unique(grouped.length):
        if width < 2:
            continue
        indices = np.flatnonzero(grouped.length == width)
        step = max((1 << 18) // int(width) ** 2, 1)
        for start in range(0, len(indices), step):
            groups = indices[start : start + step]
            q = first[groups]
            col = grouped.c[grouped.starts[groups, None] + np.arange(width)]
            key = (q[:, None], col)
            diff, prob, score = slopes(m.scores[key], m.weighted[key], physical[key], value[key], coeff)
            require(
                np.isfinite(diff).all() and np.isfinite(prob).all() and np.isfinite(score).all(),
                "invalid derivative",
            )
            negative = diff < -threshold
            affected = negative.any(2)
            at_top = leader[q, None] == col
            counts["candidates"] += int(col.size)
            counts["pairs"] += int(col.size * (width - 1))
            counts["negative_pairs"] += int(negative.sum())
            counts["violating_candidates"] += int(affected.sum())
            counts["negative_conditional"] += int((prob < -threshold).sum())
            counts["negative_restored"] += int((score < -threshold).sum())
            counts["negative_leader_restored"] += int(((score < -threshold) & at_top).sum())
            counts["leader_pairs"] += int(at_top.sum() * (width - 1))
            counts["negative_leader_pairs"] += int(negative[at_top].sum())
            any_negative[q[affected.any(1)]] = True
            top_compare[q[(affected & at_top).any(1)]] = True
            worst["pair"] = min(worst["pair"], float(diff.min()))
            worst["conditional"] = min(worst["conditional"], float(prob.min()))
            worst["restored"] = min(worst["restored"], float(score.min()))
    counts.update(owners_affected=int(any_negative.sum()), leaders_affected=int(top_compare.sum()))
    return dict(threshold=THRESHOLD, counts=counts, minima=worst)
