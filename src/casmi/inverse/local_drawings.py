"""Exact, variable-length address transport for products of a local graph transducer."""

import numpy as np
from numba import njit

from casmi.inverse import local_transduction as law
from casmi.structure import certify
from casmi.structure.pickled import ELEMENT_OF


@njit(cache=True, nogil=True)
def _duplicates(raw, off, take, slot):
    for k in range(len(slot)):
        r = take[slot[k]]
        if r != k:
            if off[k + 1] - off[k] != off[r + 1] - off[r]:
                return False
            for i in range(off[k + 1] - off[k]):
                if raw[off[k] + i] != raw[off[r] + i]:
                    return False
    return True


def collapse(raw, off, digest):
    """Endpoint symmetry and distinct parents can yield the same physical proposal."""
    if not (
        len(off) == len(digest) + 1
        and off[0] == 0
        and off[-1] == len(raw)
        and np.all(np.diff(off) > 0)
        and np.all(digest > 0)
    ):
        raise ValueError("invalid certificate stream")
    _, take, inv = np.unique(digest, return_index=True, return_inverse=True)
    # Emit in the first occurrence order, not hash order. The final scoring
    # prefix resolves ties using complete physical identity checks.
    pos = np.argsort(take)
    reverse = np.empty(len(take), np.int32)
    reverse[pos] = np.arange(len(take), dtype=np.int32)
    take = take[pos]
    slot = reverse[inv.ravel()]
    if not _duplicates(raw, off, take, slot):
        raise ValueError("two drawings share one digest")
    return take, slot


@njit(cache=True, nogil=True)
def trim(raw, off, take):
    width = np.empty(len(take), np.int32)
    for k, r in enumerate(take):
        width[k] = off[r + 1] - off[r]
    out = np.empty(width.sum(), np.int32)
    n = 0
    for r in take:
        for j in range(off[r], off[r + 1]):
            out[n] = raw[j]
            n += 1
    return out, width


@njit(cache=True, nogil=True)
def site_values(handle, rows, anchors, field):
    """Measured support compatible with the change, before any owner labels."""
    result = np.zeros(len(rows), np.float32)
    for k in range(len(rows)):
        ix = anchors[rows[k]]
        if ix >= 0:
            step, u, v, _ = handle[k]
            result[k] = field[ix, u]
            if law.RULES[step, 0] not in (law.DROP, law.CONTRACT, law.REPLACE, law.ADD):
                result[k] = (result[k] + field[ix, v]) * 0.5
    return result


@njit(cache=True, nogil=True)
def formula_matches(raw, ptr, expected, level):
    """Every drawing must have precisely the non-oracle formula claimed by its parent shift."""
    scratch = np.zeros(expected.shape[1], np.int16)
    for i, request in enumerate(level):
        start = ptr[i]
        scratch[:] = 0
        for j in range(start + 1, start + raw[start] + 1):
            x = raw[j]
            atom = ELEMENT_OF[x & 255]
            if atom < 0:
                return False
            scratch[atom] += 1
            scratch[1] += (x >> 13) & 31
        for j in range(len(scratch)):
            if scratch[j] != expected[request, j]:
                return False
    return True


@njit(cache=True, nogil=True)
def graph(code):
    """Recover atom order from a canonical drawing and derive aromatic and cycle flags."""
    n = code[0]
    labels = code[1 : n + 1].astype(np.int64)
    size = len(code) - n - 1
    ends = np.empty((size, 2), np.int64)
    order = np.empty(size, np.int64)
    for i, value in enumerate(code[n + 1 :]):
        pair, kind = divmod(value, certify.BOND_LABELS)
        u, v = divmod(pair, n)
        ends[i, 0], ends[i, 1], order[i] = u, v, kind
        if kind == 4:
            labels[u] |= law.AROMATIC
            labels[v] |= law.AROMATIC
    cycle, connected = law._cycles(n, ends, *certify.csr_of(n, ends, np.arange(size)))
    if not connected:
        raise ValueError("disconnected proposal")
    for i in range(size):
        if cycle[i]:
            labels[ends[i, 0]] |= law.RING
            labels[ends[i, 1]] |= law.RING
    return labels, ends, order
