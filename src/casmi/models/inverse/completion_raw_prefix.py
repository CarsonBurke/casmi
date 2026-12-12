"""Metric-safe ranking of generated and indexed proposals from a single query."""

import numpy as np

from casmi import metric


def prefix(indexed, novel, depth=25):
    """Return sorted local positions, including every potential boundary tie."""
    if depth <= 0 or indexed.ndim != 1 or novel.ndim != 1:
        raise ValueError("invalid prefix")
    score = np.concatenate([indexed, novel])
    if np.isnan(score).any() or np.isposinf(score).any():
        raise ValueError("non-finite active scores")
    active = np.flatnonzero(np.isfinite(score))
    if len(active) > depth:
        boundary = np.partition(score[active], -depth)[-depth]
        # Account for the tolerance being relative to the lower entry itself.
        lower = boundary - 2 * metric.TIE_RTOL * max(1, abs(boundary))
        active = active[score[active] >= lower]
    return active[np.argsort(-score[active], kind="stable")]


def ambiguous(old_rows, old_sk, proposals, new_sk):
    """Rows requiring metric keys within a single query.

    A nonzero skeleton is a necessary condition only. An unknown on either
    side requires comparing to every possible counterpart.
    """
    if not len(proposals):
        return old_rows[:0], proposals
    if not old_sk.all() or not new_sk.all():
        return old_rows, proposals
    distinct, count = np.unique(np.r_[old_sk, new_sk], return_counts=True)
    shared = distinct[count > 1]
    collision = np.isin(new_sk, shared)
    return old_rows[np.isin(old_sk, new_sk[collision])], proposals[collision]


def rejected(ordered, catalog_keys, proposal_keys, spellings):
    """Prefer the retained index over aliases, then the highest novel price."""
    used = set(catalog_keys)
    rejected = []
    for p in ordered:
        word = proposal_keys.get(p)
        if not spellings[p] or word == b"" or word in used:
            rejected.append(p)
        elif word is not None:
            used.add(word)
    return rejected
