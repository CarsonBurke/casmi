"""Coverage-adjusted source probabilities, and exact diagnostics for one-bridge moves."""

import numpy as np
from numba import njit

from casmi.inverse import completion
from casmi.structure.certify import BOND_LABELS, certificate, csr_of, skeleton_certificate


def allocate(catalogue, novel, prior, exposure):
    """Inputs are normalized within each source after collapsing exact duplicates.

    The residual probability prior * (1 - exposure) is unavailable to either source.
    """
    if not (0 < prior < 1 and 0 <= exposure <= 1 + 1e-9 and len(catalogue)):
        raise ValueError("invalid source or exposure")
    if (exposure == 0) != (len(novel) == 0):
        raise ValueError("search mass must agree with novel support")
    if not len(novel):
        return catalogue + np.log1p(-prior)
    return np.concatenate((catalogue + np.log1p(-prior), novel + np.log(prior * min(1.0, exposure))))


@njit(cache=True)
def related(labels, edges, orders, other):
    """Compare the receiving graph with a physical whole-graph certificate.

    A one-transfer witness keeps the original single bridge's other endpoint,
    moves this endpoint to another atom of its component, and transfers one H.
    """
    n = other[0]
    if n != len(labels):
        return False, False
    target = other[: other[-1]]
    raw = target[n + 1 :]
    second = np.empty((len(raw), 2), np.int64)
    for i, key in enumerate(raw):
        second[i, 0] = key // BOND_LABELS // n
        second[i, 1] = key // BOND_LABELS % n
    first_skel = skeleton_certificate(labels & 255, edges)
    second_skel = skeleton_certificate(target[1 : n + 1].astype(np.int64) & 255, second)
    same = len(first_skel) > 0 and np.array_equal(first_skel, second_skel)
    if len(raw) != len(edges):
        return same, False
    labels = labels.copy()
    edges = edges.copy()
    for j, side, old, dest in completion.repairs(labels, edges, orders, 0, True):
        if j < 0:
            continue
        labels[old] += completion.H
        labels[dest] -= completion.H
        edges[j, side] = dest
        code = certificate(labels, *csr_of(n, edges, orders))
        if np.array_equal(code, target):
            return same, True
        labels[old] -= completion.H
        labels[dest] += completion.H
        edges[j, side] = old
    return same, False
