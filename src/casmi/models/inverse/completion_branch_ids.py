"""Compact digest probes admitted only after matching full native certificates."""

import numpy as np
from numba import njit

from casmi.inverse import completion_branch as operations
from casmi.inverse import local_transduction as edits


@njit(cache=True, nogil=True)
def index(keys, start, width):
    """Use logical donor order as tie-breaker independently of storage and processing order."""
    cap = 2
    while cap * 2 < len(keys) * 3:
        cap *= 2
    table = np.full(cap, -1, np.int32)
    representative = np.empty(len(keys), np.int32)
    occurrence = np.empty(len(keys), np.int32)
    used = 0
    for q in range(len(start)):
        for k in range(start[q], start[q] + width[q]):
            val = keys[k]
            if not val:
                raise ValueError("empty digest")
            j = np.int64(val & np.uint64(cap - 1))
            while table[j] >= 0 and keys[representative[table[j]]] != val:
                j = (j + 1) & (cap - 1)
            if table[j] < 0:
                representative[used] = k
                table[j] = used
                used += 1
            occurrence[k] = table[j]
    return table, representative[:used], occurrence


@njit(cache=True, nogil=True)
def locate(keys, table, domain):
    """Return the provisional product address of each nonzero incoming digest."""
    out = np.full(len(domain), -1, np.int32)
    cap = len(table)
    for i, val in enumerate(domain):
        if val:
            j = np.int64(val & np.uint64(cap - 1))
            while table[j] >= 0:
                if keys[table[j]] == val:
                    out[i] = table[j]
                    break
                j = (j + 1) & (cap - 1)
    return out


@njit(cache=True, nogil=True)
def coverage(address, first):
    repeated = np.empty(len(address) - len(first), np.int32)
    n = 0
    for i in range(len(address)):
        if first[address[i]] != i:
            repeated[n] = i
            n += 1
    if n != len(repeated):
        raise ValueError("changed repetition count")
    return repeated


@njit(cache=True, nogil=True)
def parents(parent, start, width):
    out = np.empty(width.sum(), np.int32)
    for j in range(len(parent)):
        out[start[j] : start[j] + width[j]] = parent[j]
    return out


@njit(cache=True)
def draw(sid, packed, graph):
    atom, ends, order = operations.native.native(sid, *graph)
    move = operations.native.decode(packed)
    return edits.materialize(atom, ends, order, move)


@njit(cache=True, nogil=True)
def verify(first_sid, first_move, other_sid, other_move, graph, native):
    good = np.zeros(len(first_sid), np.bool_)
    for k in range(len(first_sid)):
        a = edits.code(*draw(first_sid[k], first_move[k], graph))
        if native:
            b = edits.code(*operations.native.native(other_sid[k], *graph))
        else:
            b = edits.code(*draw(other_sid[k], other_move[k], graph))
        good[k] = len(a) > 0 and np.array_equal(a, b)
    return good
