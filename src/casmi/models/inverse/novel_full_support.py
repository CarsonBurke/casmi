"""Sparse FIT reverse contacts in the full structure catalogue without a public-flag filter."""

import numpy as np
from numba import njit

from casmi.inverse import novel_reverse as reverse

law = reverse.law
products = reverse.products


def matched(formula, indexed):
    """One-to-one exact formula match with deterministic, outcome-independent within-formula sampling."""
    if formula.ndim != 1 or formula.shape != indexed.shape or indexed.dtype != bool:
        raise ValueError("inconsistent population")
    hashed = np.arange(len(formula), dtype=np.uint32) * np.uint32(2654435761)

    def order(mask):
        i = np.flatnonzero(mask)
        i = i[np.lexsort((hashed[i], formula[i]))]
        key = formula[i].astype(np.int64)
        ordinal = np.arange(len(i)) - np.searchsorted(key, key)
        return i, key * len(formula) + ordinal

    left, a = order(~indexed)
    right, b = order(indexed)
    _, p, q = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    return np.column_stack([left[p], right[q]])


@njit(cache=True, nogil=True)
def enumerate_keys(indices, rows, ao, atom, bo, bond, feat):
    """Pack every legal action on selected targets, retaining all witnesses of the same digest."""
    width = np.zeros(len(indices), np.int64)
    refused = used = 0
    data = np.empty((len(indices) * 256, 2), np.uint64)
    for i, owner in enumerate(indices):
        target = products.native(rows[owner], ao, atom, bo, bond, feat)
        codes, keys, moves = law.products(*target, law.ALL)
        if len(keys) + used > len(data):
            bigger = np.empty((max(len(keys) + used, 2 * len(data)), 2), np.uint64)
            bigger[:used] = data[:used]
            data = bigger
        for j, key in enumerate(keys):
            if not key:
                if codes[j, -1]:
                    raise ValueError("inconsistent action")
                refused += 1
                continue
            width[i] += 1
            data[used, 0] = key
            data[used, 1] = products.encode(moves[j])
            used += 1
    return width, data[:used], refused


def expand(width, owners, key, source, sid, slot):
    """Cross every proposed digest with every candidate and every owner, avoiding hash-based collapse."""
    if sum(width) != len(key) or len(owners) != len(width):
        raise ValueError("incomplete reverse owners")
    order = np.argsort(key, kind="stable")
    lo = np.searchsorted(key, source[slot], sorter=order)
    hi = np.searchsorted(key, source[slot], sorter=order, side="right")
    n = hi - lo
    if (n < 1).any():
        raise ValueError("unknown reverse key")
    k = order[np.arange(n.sum()) + np.repeat(hi - n.cumsum(), n)]
    q = owners[np.searchsorted(np.cumsum(width), k, side="right")]
    return q, np.repeat(sid, n), k


@njit(cache=True, nogil=True)
def verify(indices, sids, actions, rows, ao, atom, bo, bond, feat):
    """Use a digest only to identify a possible comparison, and verify both directions."""
    out = np.empty((len(indices), 6), np.int32)
    for i, owner in enumerate(indices):
        query = products.native(rows[owner], ao, atom, bo, bond, feat)
        move = products.decode(actions[i])
        parent = products.native(sids[i], ao, atom, bo, bond, feat)
        projected = law.code(*law._edit(*query, move))
        target = law.code(*query)
        if not len(projected) or not len(target):
            raise ValueError("uncertifiable contact")
        short = np.empty(len(projected) + 1, np.int32)
        short[:-1] = projected
        short[-1] = len(projected)
        rule = move[0] ^ 1
        a, b, c = reverse.certify(parent, rule, short, target)
        out[i, 0] = owner
        out[i, 1] = sids[i]
        out[i, 2] = rule
        out[i, 3] = a
        out[i, 4] = b
        out[i, 5] = c
    return out
