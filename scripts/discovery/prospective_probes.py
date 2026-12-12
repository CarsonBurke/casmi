"""Candidate-local signed support contrasts on a fixed observed menu."""

from __future__ import annotations

import numpy as np

from scripts.discovery import prospective_contrast as selector
from scripts.discovery import prospective_precision as precision

WIDTH = 16
SCALE = np.log(2.0)
ARMS = (
    "paired",
    "direct",
    "balanced",
    "repeated",
    "single",
    "component",
    "unanchored",
    "all",
    "priority",
    "one_sided",
    "null",
    "within",
    "alone",
)


def price(first, second):
    """Normalize by discordant opportunities before reading their aggregate orientation."""
    a = first != 0
    b = second != 0
    opportunities = (a != b).sum(axis=1)
    return SCALE * (a.sum(axis=1) - b.sum(axis=1)) / np.sqrt(np.maximum(1, opportunities))


def estimate(menu, ids, marks, *, fixed=None):
    def compare(side):
        obs, shift = marks[0], marks[side]
        order = fixed
        if order is None:
            order = menu.choose(ids, obs, WIDTH, shadow=shift).order
        return price(obs[:, order], shift[:, order])

    return (compare(1) + compare(2)) * 0.5


def within(groups, scores, adjustment):
    """Keep the original probability of each formula, changing only the conditional odds."""
    _, label = np.unique(groups, return_inverse=True)
    n = label.max() + 1

    def mass(x):
        out = np.full(n, -np.inf)
        np.logaddexp.at(out, label, x)
        return out

    return adjustment - (mass(scores + adjustment) - mass(scores))[label]


def components(active):
    """Components already require the same orientated path on two distinct observations."""
    return np.stack([((active.T >> bit) & 1).astype(np.uint8) for bit in precision.SHIFTS[1]])


def contrasts(groups, scores, prefix, ids, fine, balanced, repeat, location, active, anchored):
    """Compute every registered intervention. All inputs are active candidates and eligible marks."""
    menu = selector.Slate(groups, prefix, selector.probability(scores))
    direct, joint = fine
    positive, negative = joint[1:]
    if (
        joint.shape != (3, len(groups), len(ids))
        or direct.shape != joint.shape
        or active.shape != (len(location), len(groups))
        or anchored.shape != active.shape
        or np.any(anchored & ~active)
        or balanced.dtype != bool
        or repeat.dtype != bool
        or balanced.shape != ids.shape
        or repeat.shape != ids.shape
    ):
        raise ValueError("invalid physical comparisons")
    order = menu.choose(ids, positive, WIDTH, shadow=negative).order
    single = menu.choose(ids, joint[0], WIDTH).order
    primary = estimate(menu, ids, joint)

    def subset(mask):
        return estimate(menu, ids[mask], np.ascontiguousarray(joint[:, :, mask]))

    response = np.stack(
        (
            primary,
            estimate(menu, ids, direct),
            subset(balanced),
            subset(repeat),
            subset(~repeat),
            estimate(menu, location, components(active)),
            estimate(menu, location, components(active & ~anchored)),
            estimate(menu, ids, joint, fixed=slice(None)),
            estimate(menu, ids, joint, fixed=slice(WIDTH)),
            estimate(menu, ids, joint, fixed=single),
            price(positive[:, order], negative[:, order]),
            within(groups, scores, primary),
            estimate(selector.Slate(groups, prefix, np.full(len(groups), 1 / len(groups))), ids, joint),
        )
    )
    return response, menu.prefix
