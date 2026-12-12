"""Fixed support contrasts, source odds and boundary-safe proposal ranking."""

import numpy as np
from scipy.special import logsumexp

from casmi import metric
from casmi.inverse import completion_raw_prefix

PRIORS = np.array([446 / 18038, 0.15], np.float64)
LOGIT = np.log(PRIORS / (1.0 - PRIORS))


def interleave(indexed, writer):
    """Offsets on the existing catalogue logit scale. Empty markets remain empty."""
    if np.isnan(indexed).any() or np.isnan(writer).any():
        raise ValueError("invalid control or proposed scores")
    if not np.isfinite(indexed).any() or not np.isfinite(writer).any():
        return np.zeros_like(LOGIT)
    return LOGIT + logsumexp(indexed) - logsumexp(writer)


def potential(indexed, writer, depth=25):
    """Writer candidates that could enter a prefix under a source-wide common logit shift.

    Priors leave the writer ordering invariant but can move the numerical tie boundary.
    Include the largest possible tolerance at the conditional writer cutoff.
    """
    active = np.flatnonzero(np.isfinite(writer))
    if len(active) > depth:
        edge = np.partition(writer[active], -depth)[-depth]
        shift = np.max(np.abs(interleave(indexed, writer)))
        margin = 2 * metric.TIE_RTOL * (1 + abs(edge) + shift)
        active = active[writer[active] >= edge - margin]
    return active[np.argsort(-writer[active], kind="stable")]


def powers(support, links, key):
    """Mean local evidence across all distinct, permitted parent equations of each product."""
    x = support.values[:, support.names.index(key)]
    which = links["incidence"]
    count = np.bincount(which, minlength=len(links["slots"]))
    if not len(x) or not count.all() or not np.isfinite(x).all():
        raise ValueError("unsupported private proposal")
    return np.bincount(which, weights=x, minlength=len(count)) / count


def mixed(indexed, writer, retained):
    """Require all potentially paid candidates to be in the emitted prefix."""
    result = []
    for offset in interleave(indexed, writer):
        selected = completion_raw_prefix.prefix(indexed, writer + offset)
        proposed = selected[selected >= len(indexed)] - len(indexed)
        if not np.isin(proposed, retained).all():
            raise ValueError("unresolved writer boundary")
        result.append((selected, offset))
    return result
