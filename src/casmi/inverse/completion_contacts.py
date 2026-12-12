"""Find FIT supervision with the inverse of the production H move.

Only the label projection may call this search. A matched digest is a candidate
address. The full labelled graph certificate still has to agree.
"""

import numpy as np
from numba import njit

from casmi.inverse import completion
from casmi.structure import certify
from casmi.structure.pickled import ATOMIC_NUMBERS


@njit(cache=True)
def _labels(atoms):
    out = np.empty(len(atoms), np.int64)
    for i in range(len(atoms)):
        x = atoms[i]
        out[i] = int(ATOMIC_NUMBERS[x[0]]) | ((int(x[3]) + 16) << 8) | (int(x[2]) << 13)
    return out


@njit(cache=True)
def _certificate(labels, ends, orders):
    return certify.certificate(labels, *certify.csr_of(len(labels), ends, orders))


@njit(cache=True, nogil=True)
def incoming(atoms, edges, state, keys, offsets):
    """Return distinct parent offsets and a legal reverse witness for each.

    keys contains database identity digests in sorted order. offsets maps each
    back to its slot within the physical formula group. The caller excludes
    hidden representatives and compares all matched certificates afterwards.
    """
    n = len(atoms)
    action = 0
    refused = 0
    positions = [(np.int64(0), np.int64(0))]
    positions.pop()
    if not 1 <= n <= 128 or len(edges) > 511:
        return -1, refused, positions
    if len(keys) != len(offsets):
        raise ValueError("inconsistent group")
    z = _labels(atoms)
    if np.any((z & 255) == 1):
        # DigestStore folds explicit H into its neighbour, while production
        # uses the drawn heavy atom graph. Do not compare across conventions.
        return -2, refused, positions
    ends = edges.astype(np.int64)
    orders = state[:, 0].astype(np.int64)
    off, nbr, num = certify.csr_of(n, ends, np.arange(len(ends)))
    seen, work = np.empty(n, np.bool_), np.empty(n, np.int64)
    completion._connected(0, off, nbr, num, -1, seen, work)
    if not seen.all():
        return -3, refused, positions
    original = _certificate(z, ends, orders)
    if len(original) == 0:
        return -4, refused, positions
    for j, side, old, dest in completion.repairs(z, ends, orders, 0, True):
        if j < 0 or state[j, 2]:
            continue
        action += 1
        z[old] += completion.H
        z[dest] -= completion.H
        ends[j, side] = dest
        transformed = _certificate(z, ends, orders)
        ends[j, side] = old
        z[dest] += completion.H
        z[old] -= completion.H
        if len(transformed) == 0:
            refused += 1
            continue
        digest = certify.digest(transformed)
        p = np.searchsorted(keys, digest)
        if p == len(keys) or keys[p] != digest or np.array_equal(original, transformed):
            continue
        info = j | (side << 9) | (dest << 10)
        while p < len(keys) and keys[p] == digest:
            duplicate = False
            for k, _ in positions:
                if offsets[p] == k:
                    duplicate = True
                    break
            if not duplicate:
                positions.append((np.int64(offsets[p]), np.int64(info)))
            p += 1
    return action, refused, positions


@njit(cache=True, nogil=True)
def record(atoms, edges, state, info):
    """Identity certificate, or a certificate after applying a single recorded exchange."""
    labels = _labels(atoms)
    ends = edges.astype(np.int64)
    if info >= 0:
        j, side, dest = info & 511, (info >> 9) & 1, (info >> 10) & 127
        if j >= len(ends) or dest >= len(labels) or state[j, 0] != 1 or state[j, 2]:
            raise ValueError("invalid shift witness")
        old = ends[j, side]
        if old == dest or atoms[old, 2] >= 31 or atoms[dest, 2] < 1:
            raise ValueError("invalid shift site")
        ends[j, side] = dest
        labels[old] += completion.H
        labels[dest] -= completion.H
    return _certificate(labels, ends, state[:, 0].astype(np.int64))


def verify(source, parent, info):
    a = record(*source, info)
    b = record(*parent, -1)
    return len(a) > 0 and np.array_equal(a, b)


def adjusted_ranks(rows, target, donors):
    """One-based donor ranks after *physical* target deletion, zero for omissions."""
    rows = np.asarray(rows)
    donors = np.asarray(donors)
    if rows.ndim != 1 or donors.ndim != 1 or np.any(donors < 0) or np.any(donors == target):
        raise ValueError("invalid parent axes")
    live = rows[(rows >= 0) & (rows != target)]
    match = live[:, None] == donors[None, :]
    if np.any(match.sum(axis=0) > 1):
        raise ValueError("repeated visible parent")
    return np.where(match.any(axis=0), np.arange(1, len(live) + 1) @ match, 0).astype(np.int32)
