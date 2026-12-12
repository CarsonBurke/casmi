"""Assemble a center and independent branches while consuming exactly one bond per port."""

import numpy as np
from numba import njit

from casmi.inverse import completion_branch_features as descriptor
from casmi.structure.certify import BOND_LABELS, certificate, csr_of
from scripts.discovery import inverse_writer as io

METHYL = 6 + (16 << 8) + (3 << 13)
WIDTH = 1152


@njit(cache=True)
def _write(key, atoms, ends, order, slots, offset, k):
    n = key[0]
    for i in range(n):
        label = key[i + 1]
        atoms[offset + i] = label & (io.PORT - 1)
        for _ in range(label >> 20):
            slots.append(offset + i)
    for value in key[1 + n :]:
        edge = value // BOND_LABELS
        ends[k, 0] = offset + edge // n
        ends[k, 1] = offset + edge % n
        order[k] = value % BOND_LABELS
        k += 1
    return offset + n, k


@njit(cache=True)
def assemble(data, off, recipe):
    """[center, a, b, c], -1 for absent. Attach a,b,c in canonical center slot order."""
    center, a, b, c = recipe
    if center < -1 or a < 0 or b < 0 or c < -1 or (center == -1 and c >= 0):
        raise ValueError("invalid assembly")
    n = m = 0
    for j in recipe:
        if j >= 0:
            if j + 1 >= len(off):
                raise ValueError("foreign part")
            n += data[off[j]]
            m += off[j + 1] - off[j]
    m -= n + 1
    atoms = np.empty(n, np.int64)
    ends = np.empty((m, 2), np.int64)
    order = np.empty(m, np.int64)
    slots = [np.int64(0) for _ in range(0)]
    p = k = 0
    first = 0 if center >= 0 else 1
    j = recipe[first]
    p, k = _write(data[off[j] : off[j + 1]], atoms, ends, order, slots, p, k)
    degree = 2 - first + int(c >= 0)
    if len(slots) != degree:
        raise ValueError("expected one terminal for each center port")
    for t in range(degree):
        j = recipe[first + 1 + t]
        p, k = _write(data[off[j] : off[j + 1]], atoms, ends, order, slots, p, k)
        if len(slots) != degree + 1:
            raise ValueError("invalid terminal degree")
        ends[k, 0], ends[k, 1] = slots[t], slots.pop()
        order[k] = 1
        k += 1
    if p != n or k != m:
        raise ValueError("incomplete assembly")
    return atoms, ends, order


@njit(cache=True)
def cap(key):
    n = key[0]
    degree = 0
    for val in key[1 : n + 1]:
        degree += val >> 20
    m = len(key) - 1 - n + degree
    atoms = np.empty(n + degree, np.int64)
    ends = np.empty((m, 2), np.int64)
    order = np.empty(m, np.int64)
    slots = [np.int64(0) for _ in range(0)]
    _, k = _write(key, atoms, ends, order, slots, 0, 0)
    for t, u in enumerate(slots):
        atoms[n + t] = METHYL
        ends[k, 0], ends[k, 1] = u, n + t
        order[k] = 1
        k += 1
    return atoms, ends, order


@njit(cache=True)
def exact(labels, ends, order):
    code = certificate(labels, *csr_of(len(labels), ends, order))
    if not len(code):
        raise ValueError("unsupported graph identity")
    return code.astype(np.int32)


@njit(cache=True, nogil=True)
def project_caps(data, off, keys):
    packed = np.zeros((len(keys), WIDTH), np.uint8)
    counts = np.zeros(descriptor.p.FP_DIM, np.int64)
    touched = np.empty_like(counts)
    for i, j in enumerate(keys):
        labels, ends, order = cap(data[off[j] : off[j + 1]])
        descriptor.encode(labels, ends, order, packed[i], counts, touched)
    return packed
