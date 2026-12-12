"""Physical-parent selection independent of repeated rows, sites and symmetric spellings."""

import numpy as np


def distinct_top(score, skeleton, positions, budget):
    """Take all equations down through the kth distinct heavy skeleton, including ties.

    Duplicated parents cannot shrink the beam. Alternative equations from a shared
    skeleton remain available, but never count as distinct independent parents.
    A missing skeleton is never counted.
    """
    if budget < 0:
        raise ValueError("negative distinct parent budget")
    if not budget or not len(positions):
        return positions[:0]
    positions = positions[skeleton[positions] != 0]
    n = len(positions)
    if not n:
        return positions
    values = score[positions]
    size = min(n, 2 * budget)
    while True:
        if size < n:
            edge = np.partition(values, -size)[-size]
            keep = positions[values >= edge]
        else:
            keep = positions
        ordered = keep[np.argsort(-score[keep], kind="stable")]
        _, first = np.unique(skeleton[ordered], return_index=True)
        if len(first) >= budget:
            edge = score[ordered[np.partition(first, budget - 1)[budget - 1]]]
            return ordered[score[ordered] >= edge]
        if size == n:
            return ordered
        size = min(2 * size, n)


def choose(score, skeleton, natural, width, extra):
    """Global parents followed by additional natural-product skeletons."""
    if not (score.shape == skeleton.shape == natural.shape and score.ndim == 1 and np.isfinite(score).all()):
        raise ValueError("invalid measured equations")
    primary = distinct_top(score, skeleton, np.arange(len(score)), width)
    pool = np.flatnonzero(natural)
    if len(primary) and len(pool):
        pool = pool[~np.isin(skeleton[pool], skeleton[primary], kind="sort")]
    additional = distinct_top(score, skeleton, pool, extra)
    return np.r_[primary, additional], len(primary)


def physical(sid, shift, size):
    """An equation can have many owners. Canonical expansion is performed once."""
    if not (sid.shape == shift.shape and (sid >= 0).all() and (shift >= 0).all() and (shift < size).all()):
        raise ValueError("invalid graph or displacement")
    return sid.astype(np.int64) * size + shift


def reuse(keys, order):
    if not np.all(order[1:] > order[:-1]):
        raise ValueError("old physical equations not unique")
    if not len(order):
        return np.full(len(keys), -1, np.int32)
    at = np.minimum(np.searchsorted(order, keys), len(order) - 1)
    return np.where(order[at] == keys, at, -1).astype(np.int32)
