"""Corroborating edit witnesses with disjoint parents.

For two or three disjoint pairs the order of the pairs is irrelevant.
Average over the three or fifteen possible pairings of each selected
vertex set. All edge weights are the original shared-sibling discounts.
"""

from __future__ import annotations

import numpy as np


def disjoint(ptr, key, stride, counts, pair):
    """Weighted masses for four and six distinct parents.

    Computing all triples of edges would revisit each child O(k**6)
    times. For each edge, remove its endpoints and compute the remaining
    two-edge mass from weighted degrees. The only cubic term is the
    common-neighbour product of the small per-candidate edge matrix.
    """
    expected = counts.astype(np.int64) * (counts - 1) // 2
    if (
        len(pair) != len(counts)
        or ptr[0] != 0
        or ptr[-1] != len(key)
        or not np.array_equal(np.diff(ptr), expected)
        or np.any(counts < 0)
        or np.any(pair < 0)
        or stride <= 0
    ):
        raise ValueError("incorrect parent pair axis")
    a, b = np.divmod(key, stride)
    if np.any(a < 0) or np.any(a >= b):
        raise ValueError("unordered parent key")
    _, ix, freq = np.unique(key, return_inverse=True, return_counts=True)
    weight = 1.0 / freq[ix.ravel()]
    child = np.repeat(np.arange(len(pair)), expected)
    counted = np.bincount(child, weights=weight, minlength=len(pair))
    if not np.allclose(counted, pair, rtol=1e-10, atol=1e-10):
        raise ValueError("changed parent support")
    four, six = np.zeros(len(pair)), np.zeros(len(pair))
    for r in np.flatnonzero(counts >= 4):
        k = counts[r]
        segment = slice(ptr[r], ptr[r + 1])
        parent, node = np.unique(np.stack((a[segment], b[segment])), return_inverse=True)
        if len(parent) != k:
            raise ValueError("invalid distinct parent count")
        left, right = node.reshape(2, -1)
        w = weight[segment]
        adjacency = np.zeros((k, k))
        adjacency[left, right] = adjacency[right, left] = w
        if np.count_nonzero(adjacency) != 2 * len(w):
            raise ValueError("duplicated pair")
        degree = adjacency.sum(1)
        sum_edges, squares, deg_sq = counted[r], w @ w, degree @ degree
        # Ordered distinct pairs counted twice, then average the three
        # pairings per independent four-element set.
        four[r] = (sum_edges**2 + squares - deg_sq) / 6
        if k < 6:
            continue
        common = adjacency @ adjacency
        projection = common.sum(1)
        diag = common.diagonal()
        lost = degree[left] + degree[right]
        sq_lost = diag[left] + diag[right]
        edge2 = sum_edges - lost + w
        sq2 = squares - sq_lost + w**2
        # Each surviving degree d_i loses edges to the removed vertices.
        deg2 = (
            deg_sq
            - degree[left] ** 2
            - degree[right] ** 2
            - 2 * (projection[left] + projection[right] - w * lost)
            + sq_lost
            - 2 * w**2
            + 2 * common[left, right]
        )
        # Each three-edge matching appears for each of its three edges.
        six[r] = w @ (edge2**2 + sq2 - deg2) / (2 * 3 * 15)
    if np.any(four < 0) or np.any(six < 0) or not np.isfinite(four + six).all():
        raise ValueError("invalid disjoint evidence")
    return four, six


def gains(single, pair, four, six):
    """Log evidence relative to the one-parent + two-parent partition."""
    total = single + pair
    if np.any(single <= 0) or np.any(pair < 0) or np.any(four < 0) or np.any(six < 0):
        raise ValueError("impossible witness volume")
    effective = 0.5 * (1 + np.sqrt(1 + 8 * pair))
    higher = np.maximum(0, np.exp2(effective - 1) - 1 - pair)
    return np.log1p(np.array([four + six, four, higher]) / total)


def conditioned(raw, ptr, visible, formula):
    """Positive excess over the largest listed corroboration of the same formula.

    Formula ids may be absent where gains are identically zero. A
    competitor never crosses a query, including contiguous owner slices
    with the same formula. Listed products serve solely as a reference.
    """
    if (
        ptr[0] != 0
        or ptr[-1] != len(visible)
        or np.any(np.diff(ptr) < 0)
        or raw.shape[1:] != visible.shape
        or visible.shape != formula.shape
        or np.any(raw < 0)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("inconsistent catalogue exposure")
    out = np.zeros_like(raw)
    active = np.flatnonzero((raw > 0).any(0))
    if not len(active):
        return out
    ids = formula[active].astype(np.int64)
    if np.any(ids < 0):
        raise ValueError("unknown active formula")
    owner = np.searchsorted(ptr[1:], active, side="right")
    _, index = np.unique(owner * (ids.max() + 1) + ids, return_inverse=True)
    index = index.ravel()
    baseline = np.zeros((len(raw), index.max() + 1))
    for z, ref in zip(raw, baseline, strict=True):
        np.maximum.at(ref, index, z[active] * visible[active])
    out[:, active] = np.maximum(raw[:, active] - baseline[:, index], 0)
    return out
