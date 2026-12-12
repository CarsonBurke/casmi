"""Project observed K1 and K2 intact ions to rooted retained-component fingerprints."""

import numpy as np
from numba import njit

from scripts.discovery.masked_partners_build import _mix
from scripts.discovery.reaction_memory import H, PROTON


@njit(cache=True)
def fingerprint(atom, bonds, a, b, c, d):
    """Six-hop WL on the retained side, with dangling bond orders marked at the ports."""
    n = len(atom)
    mark = np.zeros(n, np.uint64)
    present = np.zeros(n, np.bool_)
    retained = np.empty_like(bonds)
    count = 0
    cuts = 0
    for e in bonds:
        u, v = e & 255, (e >> 8) & 255
        if (u == a and v == b) or (u == b and v == a):
            mark[a] += _mix(e >> 16)
            cuts += 1
        elif (u == c and v == d) or (u == d and v == c):
            mark[c] += _mix(e >> 16)
            cuts += 1
        else:
            retained[count] = e
            count += 1
    if cuts != 1 + int(c >= 0):
        raise ValueError("cut is missing")
    present[a] = True
    changed = True
    while changed:
        changed = False
        for e in retained[:count]:
            u, v = e & 255, (e >> 8) & 255
            if present[u] != present[v]:
                present[u] = present[v] = True
                changed = True
    if present[b] or (c >= 0 and (not present[c] or present[d])):
        raise ValueError("wrong retained component")
    old = np.empty(n, np.uint64)
    for i in range(n):
        old[i] = _mix(mark[i] + np.uint64(atom[i]))
    for _ in range(6):
        mark[:] = 0
        for e in retained[:count]:
            u, v = e & 255, (e >> 8) & 255
            if present[u]:
                code = np.uint64(e >> 16)
                mark[u] += _mix(old[v] + code)
                mark[v] += _mix(old[u] + code)
        for i in range(n):
            if present[i]:
                old[i] = _mix(mark[i] + _mix(old[i]))
    result = np.uint64(0)
    for i in range(n):
        if present[i]:
            result += old[i]
    return _mix(result)


@njit(cache=True)
def emit(out, owner, slot, atom, bonds, mass, a, b, c, d, query, tol):
    if mass < 90 - PROTON - 3 * H - tol:
        return
    neutral, peak, delta = query
    lo = np.searchsorted(neutral, mass - tol)
    if lo == len(neutral) or neutral[lo] > mass + tol:
        return
    key = fingerprint(atom, bonds, a, b, c, d)
    while lo < len(neutral) and neutral[lo] <= mass + tol:
        charged = _mix(key + np.uint64(delta[lo] + 4))
        out.append((np.int64(owner), np.int64(slot), np.int64(peak[lo]), np.int64(charged)))
        lo += 1


@njit(cache=True)
def side(i, j, span, u, v, mass):
    left, right = span[i], span[j] & 127
    inside = (left & 127) <= right <= ((left >> 7) & 127)
    if inside == ((left & 16384) != 0):
        return np.int64(v[i]), np.int64(u[i]), mass[i, 0]
    return np.int64(u[i]), np.int64(v[i]), mass[i, 1]


@njit(cache=True, nogil=True)
def extract(start, end, rows, ids, graph, first, second, peaks):
    ao, bo, atoms, bonds = graph
    off, u, v, masses, total = first
    span, offsets, ru, rv, prefix, layout, pairs = second
    owner_off, adduct, pmz, peak_off, mz, intensity = peaks
    out = [(np.int64(-1), np.int64(-1), np.int64(-1), np.int64(-1))]
    for i in range(start, end):
        r = rows[i]
        begin, finish = owner_off[r], owner_off[r + 1]
        for s in range(begin, finish):
            if adduct[s] != 6 and adduct[s] != 19:
                continue
            sign = 1 if adduct[s] == 6 else -1
            precursor = pmz[s]
            size = 7 * (peak_off[s + 1] - peak_off[s])
            neutral = np.empty(size, np.float64)
            peak = np.empty(size, np.int64)
            delta = np.empty(size, np.int64)
            if not size:
                continue
            low = np.min(mz[peak_off[s] : peak_off[s + 1]])
            n = 0
            for p in range(peak_off[s], peak_off[s + 1]):
                if intensity[p] < 0.01 or mz[p] < max(90, low + 5) or mz[p] >= precursor - 5:
                    continue
                for h in range(-3, 4):
                    neutral[n] = mz[p] - sign * PROTON - h * H
                    peak[n] = p
                    delta[n] = h
                    n += 1
            if not n:
                continue
            order = np.argsort(neutral[:n])
            query = neutral[order], peak[order], delta[order]
            tol = max(0.003, precursor * 1.0e-5)
            for slot in range(ids.shape[1]):
                row = ids[i, slot]
                if not row or abs(precursor - sign * PROTON - total[row]) > tol:
                    continue
                atom = atoms[ao[row] : ao[row + 1]]
                bond = bonds[bo[row] : bo[row + 1]]
                for e in range(off[row], off[row + 1]):
                    a, b = np.int64(u[e]), np.int64(v[e])
                    emit(out, i, slot, atom, bond, masses[e, 0], a, b, -1, -1, query, tol)
                    emit(out, i, slot, atom, bond, masses[e, 1], b, a, -1, -1, query, tol)
                    for f in range(off[row], e):
                        a, b, x = side(e, f, span, u, v, masses)
                        c, d, y = side(f, e, span, u, v, masses)
                        emit(out, i, slot, atom, bond, float(total[row]) - x - y, a, b, c, d, query, tol)
                at, count = layout[row]
                for packed in pairs[at : at + count]:
                    j = offsets[row] + (packed & 255)
                    k = offsets[row] + ((packed >> 8) & 255)
                    x = prefix[j] - prefix[k]
                    a, b, c, d = np.int64(ru[j]), np.int64(rv[j]), np.int64(rv[k]), np.int64(ru[k])
                    emit(out, i, slot, atom, bond, x, a, b, c, d, query, tol)
                    emit(out, i, slot, atom, bond, total[row] - x, b, a, d, c, query, tol)
    result = np.empty((len(out) - 1, 4), np.int64)
    for i in range(1, len(out)):
        result[i - 1] = out[i]
    return result
