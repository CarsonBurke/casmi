from __future__ import annotations

import numpy as np
from numba import njit

from casmi.core.structure.inchi import INCHI_BONDED, METAL  # noqa: F401  (METAL: the bonds a skeleton cuts)


LEAVES = 4096
SKELETON_BOND = 1
BOND_LABELS = 8
SKELETON_RADIX = SKELETON_BOND + 1


@njit(cache=True, inline="always")
def _mix(x: np.uint64) -> np.uint64:
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def atom_label(element: np.ndarray, charge: np.ndarray, hs: np.ndarray, radical: np.ndarray, isotope: np.ndarray) -> np.ndarray:
    return (np.asarray(element, np.int64) | (np.asarray(charge, np.int64) + 16) << 8 | np.asarray(hs, np.int64) << 13
            | np.asarray(radical, np.int64) << 18 | np.asarray(isotope, np.int64) << 21)


_SHIFT = np.int64(48)
_LOW = np.uint64((1 << 48) - 1)


@njit(cache=True)
def _cells(colour: np.ndarray, h: np.ndarray, n: int, out: np.ndarray) -> int:
    key = np.empty(n, np.int64)
    for v in range(n):
        key[v] = (colour[v] << _SHIFT) | np.int64(np.uint64(h[v]) & _LOW)
    order = np.argsort(key)
    cells, start = 0, 0
    for i in range(n):
        if i == 0 or key[order[i]] != key[order[i - 1]]:
            start = i
            cells += 1
        out[order[i]] = start
    return cells


@njit(cache=True)
def _refine(colour: np.ndarray, cells: int, off: np.ndarray, nbr: np.ndarray, bond: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    hi = colour.copy()
    new = np.empty(n, np.int64)
    lo = np.empty(n, np.uint64)
    while cells < n:
        for v in range(n):
            s = np.uint64(0)
            for e in range(off[v], off[v + 1]):
                s += _mix(np.uint64(bond[e]) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(hi[nbr[e]]))
            lo[v] = s
        count = _cells(hi, lo, n, new)
        if count == cells:
            break
        hi, new, cells = new, hi, count
    return hi, cells


@njit(cache=True)
def _leaf(colour: np.ndarray, label: np.ndarray, off: np.ndarray, nbr: np.ndarray, bond: np.ndarray, n: int,
          bonds: int, top: int) -> np.ndarray:
    out = np.empty(1 + n + bonds, np.int64)
    out[0] = n
    for v in range(n):
        out[1 + colour[v]] = label[v]
    codes = np.empty(bonds, np.int64)
    k = 0
    for v in range(n):
        for e in range(off[v], off[v + 1]):
            w = nbr[e]
            if colour[v] < colour[w]:
                codes[k] = (colour[v] * n + colour[w]) * top + bond[e]
                k += 1
    codes.sort()
    out[1 + n:] = codes
    return out


@njit(cache=True)
def _less(a: np.ndarray, b: np.ndarray) -> bool:
    for i in range(len(a)):
        if a[i] != b[i]:
            return a[i] < b[i]
    return False


@njit(cache=True)
def _twins(v: int, u: int, off: np.ndarray, nbr: np.ndarray, bond: np.ndarray) -> bool:
    if off[v + 1] - off[v] != off[u + 1] - off[u]:
        return False
    for e in range(off[v], off[v + 1]):
        w = nbr[e]
        if w == u:
            found = False
            for f in range(off[u], off[u + 1]):
                if nbr[f] == v and bond[f] == bond[e]:
                    found = True
            if not found:
                return False
            continue
        found = False
        for f in range(off[u], off[u + 1]):
            if nbr[f] == w and bond[f] == bond[e]:
                found = True
                break
        if not found:
            return False
    return True


@njit(cache=True)
def _candidates(colour: np.ndarray, off: np.ndarray, nbr: np.ndarray, bond: np.ndarray, n: int, out: np.ndarray) -> int:
    size = np.zeros(n, np.int64)
    for v in range(n):
        size[colour[v]] += 1
    first = -1
    for c in range(n):
        if size[c] > 1:
            first = c
            break
    if first < 0:
        return 0
    k = 0
    for v in range(n):
        if colour[v] != first:
            continue
        twin = False
        for i in range(k):
            if _twins(v, out[i], off, nbr, bond):
                twin = True
                break
        if not twin:
            out[k] = v
            k += 1
    return k


@njit(cache=True)
def certificate(label: np.ndarray, off: np.ndarray, nbr: np.ndarray, bond: np.ndarray, radix: int = BOND_LABELS) -> np.ndarray:
    n = len(label)
    bonds = len(nbr) // 2
    top = radix
    for e in range(len(bond)):
        if bond[e] < 0 or bond[e] >= top:
            raise ValueError("a bond label outside 0 .. radix - 1")
    colour = np.empty(n, np.int64)
    rank = np.argsort(label)
    cells = 0
    for i in range(n):
        if i == 0 or label[rank[i]] != label[rank[i - 1]]:
            start = i
            cells += 1
        colour[rank[i]] = start
    colour, cells = _refine(colour, cells, off, nbr, bond, n)
    if cells == n:
        return _leaf(colour, label, off, nbr, bond, n, bonds, top)
    stack = np.empty((n + 1, n), np.int64)
    cand = np.empty((n + 1, n), np.int64)
    ncand = np.zeros(n + 1, np.int64)
    nxt = np.zeros(n + 1, np.int64)
    stack[0] = colour
    cells_at = np.zeros(n + 1, np.int64)
    cells_at[0] = cells
    ncand[0] = _candidates(colour, off, nbr, bond, n, cand[0])
    best = np.empty(0, np.int64)
    leaves, depth = 0, 0
    while depth >= 0:
        if nxt[depth] >= ncand[depth]:
            depth -= 1
            continue
        v = cand[depth, nxt[depth]]
        nxt[depth] += 1
        c = stack[depth].copy()
        start = c[v]
        for w in range(n):
            if c[w] == start and w != v:
                c[w] = start + 1
        c, cells = _refine(c, cells_at[depth] + 1, off, nbr, bond, n)
        if cells == n:
            leaf = _leaf(c, label, off, nbr, bond, n, bonds, top)
            if len(best) == 0 or _less(leaf, best):
                best = leaf
            leaves += 1
            if leaves > LEAVES:
                return np.empty(0, np.int64)
        else:
            depth += 1
            stack[depth] = c
            cells_at[depth] = cells
            ncand[depth] = _candidates(c, off, nbr, bond, n, cand[depth])
            nxt[depth] = 0
    return best


@njit(cache=True)
def digest(cert: np.ndarray) -> np.uint64:
    h = np.uint64(0x84222325CBF29CE4) ^ np.uint64(len(cert))
    for x in cert:
        h = _mix(h ^ np.uint64(x)) * np.uint64(0x100000001B3)
    return _mix(h)


@njit(cache=True)
def csr_of(n: int, ends: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = np.zeros(n + 1, np.int64)
    for e in range(len(labels)):
        off[ends[e, 0] + 1] += 1
        off[ends[e, 1] + 1] += 1
    off = np.cumsum(off)
    at = off[:-1].copy()
    nbr = np.empty(2 * len(labels), np.int64)
    bond = np.empty(2 * len(labels), np.int64)
    for e in range(len(labels)):
        for a, b in ((ends[e, 0], ends[e, 1]), (ends[e, 1], ends[e, 0])):
            nbr[at[a]] = b
            bond[at[a]] = labels[e]
            at[a] += 1
    return off, nbr, bond


def csr(n: int, ends: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return csr_of(n, np.asarray(ends, np.int64).reshape(-1, 2), np.asarray(labels, np.int64))


@njit(cache=True)
def certificates(label: np.ndarray, element: np.ndarray, ends: np.ndarray, bond: np.ndarray) -> tuple[np.ndarray, np.uint64, np.uint64, bool]:
    n = len(label)
    off, nbr, lab = csr_of(n, ends, bond)
    cert = certificate(label, off, nbr, lab)
    skeleton = skeleton_certificate(element, ends)
    return cert, digest(cert), digest(skeleton), len(skeleton) == 0


@njit(cache=True)
def skeleton_ends(element: np.ndarray, ends: np.ndarray) -> np.ndarray:
    keep = np.empty(len(ends), np.bool_)
    for e in range(len(ends)):
        keep[e] = not (METAL[element[ends[e, 0]]] or METAL[element[ends[e, 1]]])
    return ends[keep]


@njit(cache=True)
def skeleton_certificate(element: np.ndarray, ends: np.ndarray) -> np.ndarray:
    kept = skeleton_ends(element, ends)
    off, nbr, lab = csr_of(len(element), kept, np.full(len(kept), SKELETON_BOND, np.int64))
    return certificate(element, off, nbr, lab, SKELETON_RADIX)
