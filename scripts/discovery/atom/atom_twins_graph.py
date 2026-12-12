"""Reversible single-bridge edits with no change to the molecular descriptor multiset."""

import numpy as np
from numba import njit

from scripts.discovery import atom_three_graph as tree
from scripts.discovery.masked_partners_build import _mix

WIDTH = 8
# Removing a single bond lowers the heavy degree by one and adds one H.
CAP = (1 << 7) - (1 << 4)


@njit(cache=True)
def fingerprint(atom, bond, full):
    """Element-only connectivity for conservative equivalence, all fields to check collapsed sites."""
    z = np.empty(len(atom), np.uint64)
    buf = np.empty_like(z)
    for i, w in enumerate(atom):
        z[i] = _mix(1 + (w if full else w & 15))
    for _ in range(8):
        for i in range(len(atom)):
            buf[i] = z[i] * np.uint64(0x9E3779B97F4A7C15)
        for e in bond:
            u, v = e & 255, (e >> 8) & 255
            t = np.uint64((e >> 16) if full else 0)
            buf[u] += _mix(z[v] + t)
            buf[v] += _mix(z[u] + t)
        for i in range(len(atom)):
            z[i] = _mix(buf[i])
    h = np.uint64(0)
    for c in z:
        h += c
    return _mix(h)


@njit(cache=True, inline="always")
def host(w):
    return (
        (w & 15) == 0
        and ((w >> 11) & 31) == 16
        and (w >> 26) == 4
        and (((w >> 23) & 7) == 3 and not ((w >> 16) & 1) or ((w >> 23) & 7) == 2 and ((w >> 16) & 1))
    )


@njit(cache=True, inline="always")
def _redirect(word, a, b):
    if word & 255 == a:
        return (word & ~255) | b
    if (word >> 8) & 255 == a:
        return (word & ~(255 << 8)) | (b << 8)
    raise ValueError("absent anchor")


@njit(cache=True, inline="always")
def edit(atom, bond, i, s, t, j):
    """Redirect i from s to t. j<0 swaps an H, otherwise redirect j back from t to s."""
    if s == t:
        return
    bond[i] = _redirect(bond[i], s, t)
    if j < 0:
        if atom[s] + CAP != atom[t]:
            raise ValueError("invalid H transfer")
        atom[s], atom[t] = atom[t], atom[s]
    else:
        if atom[s] != atom[t] or bond[i] >> 16 != bond[j] >> 16:
            raise ValueError("invalid paired transfer")
        bond[j] = _redirect(bond[j], t, s)


@njit(cache=True)
def context(atom, bond):
    n = len(atom)
    edges = np.empty((len(bond), 2), np.int64)
    inc = np.zeros(n, np.int64)
    for i, w in enumerate(bond):
        u, v = w & 255, (w >> 8) & 255
        edges[i, 0], edges[i, 1] = u, v
        code = 1 << (3 * ((w >> 16) - 1))
        inc[u] += code
        inc[v] += code
    labels = tree.plan.cycle._labels(n, edges)
    ok = np.zeros(len(bond), np.bool_)
    for i, w in enumerate(bond):
        ok[i] = ((w >> 16) == 1 or (w >> 16) == 5) and tree._label_zero(labels, i)
    return edges, tree._tree(n, edges), inc, ok


@njit(cache=True)
def placements(atom, bond, side, inc, i, s, sites, mult, sign, rich):
    """Enumerate the closed set of positions on the core obtained by detaching i."""
    code = 1 << (3 * ((bond[i] >> 16) - 1))
    expected = atom[s] + CAP
    baseline = inc[s] - code
    occupied = tree._in(side, i, s)
    used = 1
    sites[0], mult[0] = s, 1
    for t in range(len(atom)):
        if atom[t] != expected or inc[t] != baseline or tree._in(side, i, t) != occupied:
            continue
        edit(atom, bond, i, s, t, -1)
        h = fingerprint(atom, bond, False)
        k = 0
        while k < used and sign[k] != h:
            k += 1
        if k == WIDTH:
            edit(atom, bond, i, t, s, -1)
            return 0
        detail = fingerprint(atom, bond, True)
        edit(atom, bond, i, t, s, -1)
        if k == used:
            sites[k] = t
            mult[k] = 1
            sign[k] = h
            rich[k] = detail
            used += 1
        elif rich[k] != detail:
            # Ignore the entire orbit when coarse and detailed equivalence disagree.
            return 0
        else:
            mult[k] += 1
    return used


@njit(cache=True)
def choose(atom, bond, out, keys):
    for w in atom:
        if w & 15 == 1 or w & 15 >= 13:
            return
    edges, side, inc, ok = context(atom, bond)
    sites = np.empty(WIDTH, np.int32)
    mult = np.empty(WIDTH, np.int32)
    sign = np.empty(WIDTH, np.uint64)
    rich = np.empty(WIDTH, np.uint64)
    sign[0] = fingerprint(atom, bond, False)
    rich[0] = fingerprint(atom, bond, True)
    best = 1
    bestsize = 0
    besthash = np.uint64(0)
    for i in range(len(bond)):
        if not ok[i]:
            continue
        for axis in range(2):
            s = edges[i, axis]
            if not host(atom[s]) or ((atom[s] >> 4) & 7) < 2:
                continue
            k = placements(atom, bond, side, inc, i, s, sites, mult, sign, rich)
            if k < max(2, best):
                continue
            score = np.uint64(0)
            for r in range(k):
                score += sign[r]
            size = 0
            for v in range(len(atom)):
                size += tree._in(side, i, s) != tree._in(side, i, v)
            if k == best and (size > bestsize or (size == bestsize and score >= besthash)):
                continue
            best, bestsize, besthash = k, size, score
            for r in range(k):
                out[r, 0], out[r, 1], out[r, 2], out[r, 3], out[r, 4] = i, s, sites[r], -1, mult[r]
                keys[r] = sign[r]
    if best > 2:
        return
    # Every unordered bridge pair has a unique central side on each edge.
    for i in range(len(bond)):
        if not ok[i]:
            continue
        for j in range(i):
            if not ok[j] or bond[i] >> 16 != bond[j] >> 16:
                continue
            a, b = edges[i]
            c, d = edges[j]
            if a in (c, d) or b in (c, d):
                continue
            s = a if tree._in(side, i, a) == tree._in(side, i, c) else b
            t = c if tree._in(side, j, c) == tree._in(side, j, a) else d
            if not host(atom[s]) or atom[s] != atom[t] or inc[s] != inc[t]:
                continue
            edit(atom, bond, i, s, t, j)
            h = fingerprint(atom, bond, False)
            edit(atom, bond, i, t, s, j)
            if h == sign[0]:
                continue
            score = h + sign[0]
            if best == 2 and score >= besthash:
                continue
            best, besthash = 2, score
            for r in range(2):
                out[r, 0], out[r, 1], out[r, 2], out[r, 3], out[r, 4] = i, s, t if r else s, j, 1
            keys[0], keys[1] = sign[0], h


@njit(cache=True, nogil=True)
def select(start, end, ids, native, moves, sign):
    ao, bo, atom, bond = native
    for r in range(start, end):
        d = ids[r]
        a = atom[ao[d] : ao[d + 1]].copy()
        b = bond[bo[d] : bo[d + 1]].copy()
        choose(a, b, moves[r], sign[r])
        if not np.array_equal(a, atom[ao[d] : ao[d + 1]]) or not np.array_equal(b, bond[bo[d] : bo[d + 1]]):
            raise ValueError("irreversible switch")
