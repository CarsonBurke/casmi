"""Joint radius-two and radius-three descriptors for legal edited graphs."""

import numpy as np
from numba import njit

from casmi.structure import pickled as p
from casmi.structure.certify import csr_of


@njit(inline="always")
def put(row, idx):
    row[idx >> 3] |= 128 >> (idx & 7)


@njit(inline="always")
def morgan_bit(row, value, early):
    j = np.int64(value & np.uint64(4095))
    put(row, 2048 + j)
    if early:
        put(row, j & 2047)


@njit(cache=True)
def morgan(z, charge, hs, ring, off, nbr, edge, order, out):
    """Minimum (code,atom) per new bond set in each round. Equal atoms still update neighbors."""
    n = len(z)
    deg = np.diff(off)
    cur = np.empty(n, np.uint64)
    for i in range(n):
        hyd = hs[i]
        for j in range(off[i], off[i + 1]):
            hyd += z[nbr[j]] == 1
        h = p._combine(np.uint64(0), np.uint64(z[i]))
        h = p._combine(h, np.uint64(deg[i] + hs[i]))
        h = p._combine(h, np.uint64(hyd))
        h = p._combine(h, p._u32(charge[i]))
        h = p._combine(h, np.uint64(0))
        if ring[i]:
            h = p._combine(h, p.ONE)
        cur[i] = h
        morgan_bit(out, h, True)

    width = max(1, (len(order) + 63) // 64)
    sets = np.zeros((n, width), np.uint64)
    grown = np.zeros_like(sets)
    seen = np.empty((3 * n + 1, width), np.uint64)
    winners = np.empty(3 * n + 1, np.int64)
    cap = 1
    while cap < 6 * n + 2:
        cap *= 2
    address = np.full(cap, -1, np.int64)
    used = 0
    dead = deg == 0
    scratch = np.empty(max(1, deg.max()), np.uint64)
    nxt = np.empty_like(cur)
    for layer in range(3):
        old = used
        nxt.fill(0)
        for i in range(n):
            if dead[i]:
                continue
            for j in range(off[i], off[i + 1]):
                v, b = nbr[j], edge[j]
                grown[i, b >> 6] |= p.ONE << np.uint64(b & 63)
                for w in range(width):
                    grown[i, w] |= sets[v, w]
                kind = 12 if order[b] == 4 else order[b]
                pair = (np.uint64(kind) << p.U32) | cur[v]
                k = j - off[i]
                while k and scratch[k - 1] > pair:
                    scratch[k] = scratch[k - 1]
                    k -= 1
                scratch[k] = pair
            code = p._combine(np.uint64(layer), cur[i])
            for j in range(deg[i]):
                pair = scratch[j]
                code = p._combine(code, p._combine(p._combine(np.uint64(0), pair >> p.U32), pair & p.M32))
            nxt[i] = code
            s = np.int64(p._set_hash(grown[i]) & np.uint64(cap - 1))
            while address[s] >= 0:
                t = address[s]
                same = True
                for w in range(width):
                    if seen[t, w] != grown[i, w]:
                        same = False
                        break
                if same:
                    break
                s = (s + 1) & (cap - 1)
            t = address[s]
            if t < 0:
                address[s] = used
                for w in range(width):
                    seen[used, w] = grown[i, w]
                winners[used] = i
                used += 1
            elif t < old or nxt[winners[t]] <= code:
                dead[i] = True
            else:
                dead[winners[t]] = True
                winners[t] = i
        for j in range(old, used):
            morgan_bit(out, nxt[winners[j]], layer < 2)
        cur, nxt = nxt, cur
        sets[:] = grown


@njit(cache=True)
def emit(labels, ends, order, adj, row, counts, touched):
    """Exact native-order bit projection. A caller may share adjacency with cut measurements."""
    off, nbr, edge = adj
    n, m = len(labels), len(order)
    z = labels & 255
    hs = (labels >> 13) & 31
    ring = (labels >> 18) & 1
    charge = ((labels >> 8) & 31) - 16
    morgan(z, charge, hs, ring, off, nbr, edge, order, row)
    codes = np.empty(n, np.int64)
    for i in range(n):
        deg = off[i + 1] - off[i]
        pi = 0
        for j in range(off[i], off[i + 1]):
            pi += order[edge[j]] - 1
        if (labels[i] >> 19) & 1:
            pi = 1
        elif (z[i] == 15 or z[i] == 16) and deg >= 3:
            pi = 0
        codes[i] = (deg % 7) | ((pi % 3) << 3) | (p.AP_TYPE[z[i]] << 5)
    nbits = p._pairs_torsions(n, m, z, codes, ends[:, 0], ends[:, 1], off, nbr, counts, touched, 0)
    for j in range(nbits):
        bit = touched[j]
        put(row, 2048 + bit)
        counts[bit] = 0


@njit(cache=True)
def encode(labels, ends, order, row, counts, touched):
    emit(labels, ends, order, csr_of(len(labels), ends, np.arange(len(order))), row, counts, touched)
