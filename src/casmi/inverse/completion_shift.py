"""Sparse precursor-to-product transport over every legal single-bridge hydrogen exchange.

A six-hop index locates contacts. Only a separately certified graph can establish
identity. The screening score approximates the explicit radius-two inverse
channel. Its final leaf messages exclude duplicate bond environments.
"""

import numpy as np
from numba import njit

from casmi.inverse import completion
from casmi.structure.certify import _mix, csr_of
from casmi.structure.pickled import ATOMIC_NUMBERS, ONE, U32, _combine, _u32


@njit(cache=True, inline="always")
def _invariant(atom, degree, h):
    value = _combine(np.uint64(0), np.uint64(ATOMIC_NUMBERS[atom[0]]))
    value = _combine(value, np.uint64(degree + h))
    value = _combine(value, np.uint64(h))
    value = _combine(value, _u32(atom[3]))
    value = _combine(value, np.uint64(0))
    return _combine(value, ONE) if atom[5] else value


@njit(cache=True)
def _score(degree, nbr, bond, atom, tmp, work, buf, seen, bits, incl, regions, leader, q, users, dest):
    """One projection per graph. Reuse it across every authorised query."""
    n = len(atom)
    count = 0
    for i in range(n):
        addr = np.int64(atom[i] & np.uint64(2047))
        if not seen[addr]:
            seen[addr] = True
            bits[count] = addr
            count += 1
    for level in range(2):
        src = atom if level == 0 else tmp
        out = tmp if level == 0 else work
        for i in range(n):
            width = degree[i]
            for k in range(width):
                buf[k] = (np.uint64(bond[i, k]) << U32) | src[nbr[i, k]]
            h = completion._invariant(level, src[i], buf[:width])
            out[i] = h
            if level == 0 and width:
                addr = np.int64(h & np.uint64(2047))
                if not seen[addr]:
                    seen[addr] = True
                    bits[count] = addr
                    count += 1
    # Each radius-two atom environment is the union of its neighbours'
    # incident bonds. Keep the first code per bond set as in folded Morgan.
    used = 0
    for i in range(n):
        if degree[i] < 2:
            continue
        same = True
        for word in range(incl.shape[1]):
            value = incl[i, word]
            for k in range(degree[i]):
                value |= incl[nbr[i, k], word]
            regions[used, word] = value
            same &= value == incl[i, word]
        if same:
            continue
        j = 0
        while j < used:
            if regions[j, 0] == regions[used, 0]:
                equal = True
                for word in range(1, incl.shape[1]):
                    equal &= regions[j, word] == regions[used, word]
                if equal:
                    break
            j += 1
        if j == used:
            leader[used] = work[i]
            used += 1
        else:
            leader[j] = min(leader[j], work[i])
    for j in range(used):
        addr = np.int64(leader[j] & np.uint64(2047))
        if not seen[addr]:
            seen[addr] = True
            bits[count] = addr
            count += 1
    total = np.sqrt(count)
    for j, k in enumerate(users):
        s = 0.0
        for p in range(count):
            s += q[k, bits[p]]
        dest[j] = s / total
    for p in range(count):
        seen[bits[p]] = False
    # Refine four more times with a commutative neighbourhood update.
    # This is an index only, never the molecular equality predicate.
    for level in range(4):
        src = work if level % 2 == 0 else tmp
        out = tmp if level % 2 == 0 else work
        for i in range(n):
            h = src[i] * np.uint64(0xD6E8FEB86659FD93)
            for k in range(degree[i]):
                h += _mix(src[nbr[i, k]] + np.uint64(bond[i, k]))
            out[i] = _mix(h)
    value = np.uint64(0)
    for i in range(n):
        value += work[i]
    return value


@njit(cache=True, nogil=True)
def expand(atoms, edges, state, q, users):
    """Every non-ring single edge, either endpoint and each free H on the same side."""
    n = len(atoms)
    if not 1 <= n <= 128 or len(edges) > 511:
        raise ValueError("unsupported precursor")
    off, nei, num = csr_of(n, edges, np.arange(len(edges)))
    degree = np.diff(off)
    width = int(max(degree)) + 1
    nbr = np.empty((n, width), np.int64)
    bond = np.empty_like(nbr)
    atom = np.empty(n, np.uint64)
    for i in range(n):
        atom[i] = _invariant(atoms[i], degree[i], int(atoms[i, 2]))
        for k in range(degree[i]):
            pos = off[i] + k
            nbr[i, k] = nei[pos]
            kind = state[num[pos], 0]
            bond[i, k] = 12 if kind == 4 else kind
    incl = np.zeros((n, max((len(edges) + 63) // 64, 1)), np.uint64)
    regions = np.empty_like(incl)
    leader = np.empty(n, np.uint64)
    for j in range(len(edges)):
        for s in range(2):
            incl[edges[j, s], j >> 6] |= ONE << np.uint64(j & 63)
    tmp = np.empty_like(atom)
    work = np.empty_like(atom)
    buf = np.empty(width, np.uint64)
    seen = np.zeros(2048, np.bool_)
    bits = np.empty(n * 3, np.int64)
    view = np.empty(n, np.bool_)
    queue = np.empty(n, np.int64)
    cap = 1 + n * len(edges)
    info = np.empty(cap, np.uint32)
    keys = np.empty(cap, np.uint64)
    price = np.empty((cap, len(users)), np.float32)
    keys[0] = _score(
        degree, nbr, bond, atom, tmp, work, buf, seen, bits, incl, regions, leader, q, users, price[0]
    )
    info[0] = 0
    count = 1
    completion._connected(0, off, nei, num, -1, view, queue)
    if view.all():
        for j in range(len(edges)):
            if state[j, 0] != 1 or state[j, 2]:
                continue
            a = int(edges[j, 0])
            b = int(edges[j, 1])
            completion._connected(a, off, nei, num, j, view, queue)
            left = view.sum()
            if view[b]:
                raise ValueError("incorrect bridge flag")
            for side in range(2):
                old, fixed = (a, b) if side == 0 else (b, a)
                if atoms[old, 2] >= 31:
                    continue
                size = n - left if side == 0 else left
                slot = 0
                while nbr[old, slot] != fixed:
                    slot += 1
                peer = 0
                while nbr[fixed, peer] != old:
                    peer += 1
                final = degree[old] - 1
                nbr[old, slot], bond[old, slot] = nbr[old, final], bond[old, final]
                moved = ONE << np.uint64(j & 63)
                incl[old, j >> 6] ^= moved
                h = atom[old]
                degree[old] -= 1
                atom[old] = _invariant(atoms[old], degree[old], int(atoms[old, 2]) + 1)
                for target in range(n):
                    if view[target] != view[old] or target == old or atoms[target, 2] < 1:
                        continue
                    keep = atom[target]
                    nbr[fixed, peer] = target
                    nbr[target, degree[target]] = fixed
                    bond[target, degree[target]] = 1
                    degree[target] += 1
                    atom[target] = _invariant(atoms[target], degree[target], int(atoms[target, 2]) - 1)
                    incl[target, j >> 6] ^= moved
                    keys[count] = _score(
                        degree,
                        nbr,
                        bond,
                        atom,
                        tmp,
                        work,
                        buf,
                        seen,
                        bits,
                        incl,
                        regions,
                        leader,
                        q,
                        users,
                        price[count],
                    )
                    matched = atoms[old, 0] == atoms[target, 0] and atoms[old, 4] == atoms[target, 4]
                    info[count] = j | (side << 9) | (target << 10) | (int(matched) << 17) | (size << 18)
                    count += 1
                    incl[target, j >> 6] ^= moved
                    atom[target] = keep
                    degree[target] -= 1
                incl[old, j >> 6] ^= moved
                atom[old] = h
                degree[old] += 1
                nbr[fixed, peer] = old
                nbr[old, slot] = fixed
                bond[old, slot] = 1
    return keys[:count], info[:count], price[:count]


def decode(encoded):
    value = int(encoded)
    return value & 511, (value >> 9) & 1, (value >> 10) & 127
