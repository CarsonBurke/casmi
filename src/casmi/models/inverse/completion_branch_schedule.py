"""Group candidate observations by physical graph, preserving every conditional roster position."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def assignment(owner, start, width, index, graphs):
    """Skip deterministic singletons. Share one physical observation across related parents."""
    counts = np.zeros(graphs, np.int32)
    offset = np.empty(len(width) + 1, np.int32)
    offset[0] = 0
    for q in range(len(width)):
        a, n = start[q], width[q]
        offset[q + 1] = offset[q] + n
        if n > 1:
            for i in range(a, a + n):
                counts[index[i]] += 1
    if offset[-1] < 0:
        raise ValueError("too many legal products")
    begin = np.zeros(graphs + 1, np.int32)
    for i in range(graphs):
        begin[i + 1] = begin[i] + counts[i]
    addresses = np.full(offset[-1], -1, np.int32)
    recipients = np.full(begin[-1], -1, np.int16)
    counts.fill(0)
    for q in range(len(width)):
        u = owner[q]
        a, n = start[q], width[q]
        if n <= 1:
            continue
        for k in range(n):
            g = index[a + k]
            j = begin[g]
            while j < begin[g] + counts[g] and recipients[j] != u:
                j += 1
            if j == begin[g] + counts[g]:
                counts[g] += 1
                recipients[j] = u
            addresses[offset[q] + k] = j
    cursor = 0
    for g in range(graphs):
        a = begin[g]
        begin[g] = cursor
        for j in range(a, a + counts[g]):
            recipients[cursor] = recipients[j]
            cursor += 1
    begin[-1] = cursor
    for q in range(len(width)):
        a, n = start[q], width[q]
        if n > 1:
            for k in range(n):
                g = index[a + k]
                j = begin[g]
                while recipients[j] != owner[q]:
                    j += 1
                    if j >= begin[g + 1]:
                        raise ValueError("recipient indexing drift")
                addresses[offset[q] + k] = j
    return offset, addresses, begin, recipients[:cursor]


@njit(cache=True, nogil=True)
def reuse(graph, user, start, recipients):
    """Earlier observation positions for the same recipient and verified identical projection."""
    out = np.full(len(recipients), -1, np.int32)
    for i, g in enumerate(graph):
        if g < 0 or user[i] < 0:
            continue
        for j in range(start[g], start[g + 1]):
            if recipients[j] == user[i] and out[j] < 0:
                out[j] = i
    return out


@njit(cache=True, nogil=True)
def active(begin, measured):
    ids = np.empty(len(begin) - 1, np.int32)
    n = 0
    for j in range(len(ids)):
        for k in range(begin[j], begin[j + 1]):
            if measured[k] < 0:
                ids[n] = j
                n += 1
                break
    return ids[:n]


@njit(cache=True, nogil=True)
def triangles(atom_off, bonds):
    """Detect every 3-ring before reusing ordering-sensitive torsion descriptors."""
    n = len(atom_off) - 1
    for i in range(n):
        for j in range(atom_off[i], atom_off[i + 1]):
            b = bonds[j]
            if b <= i:
                continue
            for k in range(atom_off[b], atom_off[b + 1]):
                c = bonds[k]
                if c <= b:
                    continue
                for z in range(atom_off[i], atom_off[i + 1]):
                    if bonds[z] == c:
                        return True
    return False
