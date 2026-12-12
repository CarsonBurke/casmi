"""Observed carrier-aware single and double bridge evidence for each competing product."""

import numpy as np
from numba import njit

from casmi.structure import certify, pickled
from scripts.discovery import ion_bridge_match as match

# For each depth: direct, loss, joint, zero-H, one-H, proton-only joint.
# Each channel uses both fraction and peak-count weighting.
N = 6
WIDTH = 4 * N + 2


@njit(cache=True)
def tree(atom, ends, order, adj):
    """Accumulate compositions and bridge intervals in a single depth-first pass."""
    n = len(atom)
    off, nbr, ids = adj
    parent = np.full(n, -1, np.int64)
    enter = np.full(n, -1, np.int64)
    stop = np.empty(n, np.int64)
    low = np.empty(n, np.int64)
    next_pos = off[:-1].copy()
    formulas = np.zeros((n, 24), np.int16)
    for i in range(n):
        k = pickled.ELEMENT_OF[atom[i] & 255]
        if k < 0 or k >= 16:
            raise ValueError("invalid element")
        formulas[i, k + 8] = 1
        formulas[i, 9] += (atom[i] >> 13) & 31
    cuts = np.empty(n, np.int64)
    count, tick, u = 0, 1, 0
    enter[0] = low[0] = 0
    while True:
        if next_pos[u] < off[u + 1]:
            pos = next_pos[u]
            next_pos[u] += 1
            v, j = nbr[pos], ids[pos]
            if enter[v] < 0:
                enter[v] = low[v] = tick
                parent[v] = j
                tick += 1
                u = v
            elif j != parent[u]:
                low[u] = min(low[u], enter[v])
            continue
        stop[u] = tick
        if u == 0:
            break
        j = parent[u]
        v = ends[j, 0] + ends[j, 1] - u
        for k in range(8, 24):
            formulas[v, k] += formulas[u, k]
        if low[u] > enter[v]:
            if not 1 <= order[j] <= match.TRANSFER:
                raise ValueError("unsupported bridge")
            formulas[u, 4] = order[j]
            cuts[count] = u
            count += 1
        low[v] = min(low[v], low[u])
        u = v
    if tick != n:
        raise ValueError("disconnected placement")
    return formulas, cuts[:count], enter, stop


@njit(cache=True, inline="always")
def central(formulas, enter, stop, a, b, out):
    """After removing two bridges only the central product touches both breaks."""
    if enter[a] <= enter[b] < stop[a]:
        for k in range(8, 24):
            out[k] = formulas[a, k] - formulas[b, k]
    elif enter[b] <= enter[a] < stop[b]:
        for k in range(8, 24):
            out[k] = formulas[b, k] - formulas[a, k]
    else:
        for k in range(8, 24):
            out[k] = formulas[0, k] - formulas[a, k] - formulas[b, k]
    out[4] = min(match.TRANSFER, formulas[a, 4] + formulas[b, 4])


@njit(cache=True)
def index(peaks, table):
    heads = np.empty((2, match.BINS), np.int32)
    cap = match.PEAKS * 2 * (2 * match.TRANSFER + 1)
    links = np.empty((cap * 12, 2), np.int32)
    metadata = np.empty((cap, 5), np.int16)
    keys = np.empty((cap, 3), np.float64)
    match._index(peaks, table, heads, links, metadata, keys)
    return heads, links, metadata, keys, table


@njit(cache=True)
def assess(ref, full, side, direction, inside, outside, best):
    heads, links, metadata, keys, table = ref
    order = side[4]
    for branch in range(2):
        cell = match._bucket(outside if branch else inside) & (match.BINS - 1)
        link = heads[branch, cell]
        while link >= 0:
            rec = links[link, 1]
            link = links[link, 0]
            p, code, carrier, h, alias = metadata[rec]
            if abs(h) > order or alias <= order:
                continue
            direct = abs(keys[rec, 0] - inside)
            loss = abs(keys[rec, 1] - outside)
            tol = keys[rec, 2]
            if (branch and (loss > tol or direct <= tol)) or (not branch and direct > tol):
                continue
            if not match._feasible(full, side, table[code], direction, carrier, h):
                continue
            # The same broad physical tolerance as the candidate inventory,
            # with decreasing influence for imprecise assignments.
            a = 1.0 / (1.0 + (6.0 * direct / tol) ** 2) if direct <= tol else 0.0
            b = 1.0 / (1.0 + (6.0 * loss / tol) ** 2) if loss <= tol else 0.0
            pair = np.sqrt(a * b)
            best[p, 0] = max(best[p, 0], a)
            best[p, 1] = max(best[p, 1], b)
            best[p, 2] = max(best[p, 2], pair)
            if h == 0:
                best[p, 3] = max(best[p, 3], pair)
            elif abs(h) == 1:
                best[p, 4] = max(best[p, 4], pair)
            if carrier == 0:
                best[p, 5] = max(best[p, 5], pair)


@njit(cache=True)
def measure(graph, ref, peaks, out):
    formulas, cuts, enter, stop = graph
    full = formulas[0]
    total = match._mass(full, 8)
    scratch = np.zeros(24, np.int16)
    best = np.zeros((2, len(peaks), N), np.float32)
    tag = np.uint64(0)
    for i, a in enumerate(cuts):
        side = formulas[a]
        x = match._mass(side, 8)
        y = total - x
        token = np.uint64(np.rint(min(x, y) * 1e6)) * np.uint64(4) + np.uint64(side[4])
        tag += certify._mix(token)
        assess(ref, full, side, 0, x, y, best[0])
        assess(ref, full, side, 1, y, x, best[0])
        for j in range(i):
            central(formulas, enter, stop, a, cuts[j], scratch)
            mass = match._mass(scratch, 8)
            assess(ref, full, scratch, 0, mass, total - mass, best[1])
    power = 0.0
    count = 0
    for p in range(len(peaks)):
        if peaks[p, 0] == 0:
            continue
        power += peaks[p, 3]
        count += 1
        for j in range(2):
            for k in range(N):
                x = best[j, p, k]
                out[j * 2 * N + k] += x * peaks[p, 3]
                out[j * 2 * N + k + N] += x
    if not power > 0:
        raise ValueError("missing observations")
    for j in range(2):
        for k in range(N):
            out[j * 2 * N + k] /= power
            out[j * 2 * N + k + N] /= count
    out[-2] = len(cuts)
    out[-1] = len(cuts) * (len(cuts) - 1) / 2
    return tag
