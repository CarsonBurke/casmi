"""One identity axis for two independently resolved writer inventories."""

from __future__ import annotations

import numpy as np


def prefix(left, right, split):
    """Combine query-local class labels in disjoint namespaces. Padding stays -1."""
    if (
        left.ndim != 2
        or right.ndim != 2
        or len(left) != len(right)
        or np.any(left >= split)
        or min(left.min(), right.min()) < -1
        or np.any(left == 0)
        or np.any(right == 0)
    ):
        raise ValueError("invalid pre-resolved physical identity")
    return np.column_stack((left, np.where(right > 0, right + split - 1, -1))).astype(np.int32)


def overlaps(flat, skeleton, divide):
    """Addresses needing keys. Each side has already closed its own aliases."""
    if flat.ndim != 2 or not 0 < divide < flat.shape[1]:
        raise ValueError("wrong split point")
    active = flat >= 0
    if np.any(flat[active] >= len(skeleton)) or not skeleton[flat[active]].all():
        raise ValueError("unknown active skeleton")
    use = np.zeros_like(active)
    for i, row in enumerate(flat):
        sk = np.where(active[i], skeleton[row], np.uint64(0))
        shared = np.intersect1d(sk[:divide], sk[divide:])
        if len(shared):
            use[i] = np.isin(sk, shared[shared != 0])
    return np.flatnonzero(use)


def close(aliases, positions, keys):
    """Collapse equal-key positions by owner. An unparseable key cannot be issued."""
    if (
        positions.ndim != 1
        or keys.shape != positions.shape
        or np.any(positions < 0)
        or np.any(positions >= aliases.size)
        or np.any(np.diff(positions) <= 0)
    ):
        raise ValueError("untrusted identity alignment")
    out = aliases.copy()
    flat = out.reshape(-1)
    if np.any(flat[positions] <= 0):
        raise ValueError("blocked key in overlap")
    starts = np.r_[0, np.flatnonzero(np.diff(positions // out.shape[1])) + 1, len(positions)]
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        ids = positions[a:b]
        if not len(ids):
            continue
        group = keys[a:b]
        _, first, inverse = np.unique(group, return_index=True, return_inverse=True)
        flat[ids] = np.where(group != b"", flat[ids[first[inverse]]], -1)
    return out
