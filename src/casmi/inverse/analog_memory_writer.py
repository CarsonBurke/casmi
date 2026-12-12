"""Marginalize parent explanations on the same measured likelihood as the inventory.

C is the rooted-completion channel. W is the parent-reconstruction channel.
All observed sources use one physical model. Scores here are log likelihoods;
the reader never sees which graph came through a writer.
"""

from __future__ import annotations

import numpy as np

from casmi.inverse.analog_memory_presence import Classes, _sum


def corroboration(base, gain, preserved, free):
    """Sum baseline and extra path volumes stably, including exactly zero extra evidence."""
    if gain.shape != base.shape or not np.isfinite(gain).all() or (gain < 0).any():
        raise ValueError("invalid extra parent volume")
    added = np.full(gain.shape, -np.inf)
    active = gain > 0
    x = gain[active].astype(float)
    # log(exp(x)-1) without overflow for highly supported structures.
    added[active] = x + np.log(-np.expm1(-x))
    return base + np.logaddexp(preserved, free + added)


class Writer:
    """A single posterior over D + C + W issued drawings.

    All arrays share N measurements. D has J columns. C and W have K each.
    The absent-route prior includes the probability of unavailable candidates.
    Removing a candidate therefore never entitles alternatives to its mass.
    -1 in alias blocks catalogue duplicates, unauthorized keys and padding.
    Each surviving metric identity receives one price after formula evidence.
    """

    def __init__(self, prior, measured, before, delta, alias, gain, represented):
        if prior.ndim != 2 or gain.ndim != 2:
            raise ValueError("malformed writer inputs")
        n, k = gain.shape
        if not (
            n
            and k
            and len(prior) == n
            and measured.shape == prior.shape
            and prior.shape[1]
            and before.shape == delta.shape == alias.shape == (n, 2 * k)
            and represented.shape == (n, k)
            and represented.dtype == bool
            and np.isfinite(delta).all()
            and np.array_equal(np.isfinite(measured), np.isfinite(prior))
        ):
            raise ValueError("unmatched proposal sources")
        if any(np.isnan(a).any() or np.isposinf(a).any() for a in (prior, measured, before)):
            raise ValueError("bad active price")
        self.catalogue = measured.astype(float, copy=False)
        self.k = k
        self.classes = Classes.build(alias, 2 * k)
        wide = Classes.build(alias[:, k:], k)
        prior_score = before[:, k:]
        physical = before.astype(float, copy=False) + delta
        z = physical[:, k:]
        free = _sum(prior, 1)[:, None]
        available = _sum(wide.distinct(prior_score), 1)
        evidence = _sum(wide.distinct(z), 1)
        keep = (available - evidence + _sum(measured, 1))[:, None]
        self.completion = physical[:, :k] + free
        self.reconstruction = z + keep
        self.raw = self.reconstruction + gain
        self.absolute = z + free + gain
        self.paths = corroboration(z, gain, keep, free)
        self.represented = represented
        self.independent = gain > 0

    def prices(self, mode="paths", adjustment=None):
        """All offers in D,C,W order. Formula updates are candidate-aligned log increments."""
        if mode not in ("db", "c", "w", "cw", "raw", "free", "paths", "missing", "external"):
            raise ValueError("unknown absence model")
        d = self.catalogue
        c = self.completion
        if mode == "db" or mode == "w":
            c = np.full_like(c, -np.inf)
        if mode in ("db", "c"):
            w = np.full_like(c, -np.inf)
        elif mode in ("w", "cw"):
            w = self.reconstruction
        elif mode == "raw":
            w = self.raw
        elif mode == "free":
            w = self.absolute
        elif mode == "paths":
            w = self.paths
        else:
            active = ~self.represented
            if mode == "external":
                active = active | self.independent
            w = np.where(active, self.paths, -np.inf)
        offers = np.column_stack((c, w))
        if adjustment is not None:
            width = d.shape[1]
            if adjustment.shape != (len(d), width + 2 * self.k) or not np.isfinite(adjustment).all():
                raise ValueError("invalid formula correction")
            d = d + adjustment[:, :width]
            offers += adjustment[:, width:]
        return np.column_stack((d, self.classes.distinct(offers)))
