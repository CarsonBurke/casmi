"""Exact comparison of local environments on two stored molecular graphs.

Equal labels at a given radius have equal multisets of labeled neighbors
from the previous radius. The comparison uses no hash and makes no arbitrary
atom correspondence. The labels need not identify a global graph isomorphism.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.forward.data import I_C, I_N, I_O


@njit(cache=True, nogil=True)
def _colors(keys, boundary):
    """Intern short integer tuples jointly. Return the surplus share of each class."""
    ids = np.empty(len(keys), np.int32)
    reps = np.empty(len(keys), np.int32)
    counts = np.zeros((len(keys), 2), np.int32)
    n = 0
    for i in range(len(keys)):
        k = 0
        while k < n:
            match = True
            for j in range(keys.shape[1]):
                if keys[i, j] != keys[reps[k], j]:
                    match = False
                    break
            if match:
                break
            k += 1
        if k == n:
            reps[k] = i
            n += 1
        ids[i] = k
        counts[k, int(i >= boundary)] += 1
    extra = np.empty(len(keys), np.float64)
    for i, k in enumerate(ids):
        side = int(i >= boundary)
        extra[i] = max(0.0, 1 - counts[k, 1 - side] / counts[k, side])
    return ids, extra


@njit(cache=True, nogil=True)
def local_surplus(x, y):
    """Two rounds of multiset refinement and a bond class from radius-one ends."""
    ax, bx, tx = x
    ay, by, ty = y
    n, m = len(ax) + len(ay), len(bx) + len(by)
    edges = np.empty((m, 2), np.int32)
    edges[: len(bx)] = bx
    edges[len(bx) :] = by + len(ax)
    types = np.concatenate((tx, ty))
    colors, _ = _colors(np.concatenate((ax, ay)), len(ax))
    degrees = np.zeros(n, np.int32)
    for a, b in edges:
        degrees[a] += 1
        degrees[b] += 1
    keys = np.empty((n, 1 + degrees.max()), np.int32)
    code = np.empty((m, 3), np.int32)
    for radius in range(2):
        keys.fill(-1)
        keys[:, 0] = colors
        degrees.fill(0)
        for i, (a, b) in enumerate(edges):
            order, conj, ring = types[i]
            bond = order * 4 + conj * 2 + ring
            code[i, 0] = bond
            for u, v in ((a, b), (b, a)):
                new = bond * n + colors[v]
                degrees[u] += 1
                pos = degrees[u]
                while pos > 1 and keys[u, pos - 1] > new:
                    keys[u, pos] = keys[u, pos - 1]
                    pos -= 1
                keys[u, pos] = new
        colors, sites = _colors(keys, len(ax))
        if radius == 0:
            for i, (a, b) in enumerate(edges):
                code[i, 1] = min(colors[a], colors[b])
                code[i, 2] = max(colors[a], colors[b])
    _, bonds = _colors(code, len(bx))
    return sites, bonds


@njit(cache=True, nogil=True)
def _group_atoms(atoms, bonds, types):
    """Necessary local motifs, not an assertion that a reaction will occur."""
    groups = []
    for a in range(len(atoms)):
        el, h = atoms[a, 0], atoms[a, 2]
        if h > 0 and el == I_O:
            groups.append((0, a, a, a))  # hydroxyl
        if h > 0 and el == I_N:
            groups.append((1, a, a, a))  # NHx
    for i, (s, t) in enumerate(bonds):
        for a, b in ((int(s), int(t)), (int(t), int(s))):
            if atoms[a, 0] != I_C:
                continue
            el = atoms[b, 0]
            if types[i, 0] == 1 and atoms[a, 2] == 3 and el in (I_O, I_N):
                groups.append((4, a, b, b))  # heteroatom-bound methyl
                if el == I_O:
                    groups.append((5, a, b, b))  # methoxy
            if types[i, 0] != 2 or el != I_O:
                continue
            groups.append((2, a, b, b))  # carbonyl
            for j, (u, v) in enumerate(bonds):
                if types[j, 0] == 1 and (u == a or v == a):
                    c = int(v if u == a else u)
                    if atoms[c, 0] == I_O:
                        groups.append((3, a, b, c))  # O=C-O
    return groups


@njit(cache=True, nogil=True)
def geometry(graph, site):
    """Local donor to acceptor paths. Distances are on the parent before cleavage."""
    atoms, bonds, types = graph
    n = len(atoms)
    contacts = []
    near = np.zeros(n, np.float64)
    degree = np.zeros(n, np.int32)
    for u, v in bonds:
        degree[u] += 1
        degree[v] += 1
    nbr = np.empty((n, degree.max()), np.int32)
    degree.fill(0)
    for u, v in bonds:
        nbr[u, degree[u]] = v
        nbr[v, degree[v]] = u
        degree[u] += 1
        degree[v] += 1
    queue = np.empty(n, np.int32)
    dist = np.empty(n, np.int32)
    for a in range(n):
        if atoms[a, 0] not in (I_O, I_N) or atoms[a, 2] == 0:
            continue
        queue[0] = a
        p, stop = 0, 1
        dist.fill(-1)
        dist[a] = 0
        while p < stop:
            u = queue[p]
            p += 1
            if dist[u] >= 5:
                continue
            for i in range(degree[u]):
                v = nbr[u, i]
                if dist[v] >= 0:
                    continue
                dist[v] = dist[u] + 1
                queue[stop] = v
                stop += 1
                if dist[v] < 2 or atoms[v, 0] not in (I_N, I_O) or atoms[v, 3] > 2:
                    continue
                near[a] = max(near[a], 1.0 / dist[v])
                near[v] = max(near[v], 1.0 / dist[v])
                edit = max(site[a], site[v])
                if edit > 0:
                    contacts.append((a, int(v), int(dist[v]), edit))
    groups = []
    for kind, a, b, c in _group_atoms(atoms, bonds, types):
        weight = 1 + max(site[a], site[b], site[c]) + max(near[a], near[b], near[c])
        groups.append((kind, a, b, c, weight))
    hetero = []
    total = 0.0
    for i in range(n):
        if site[i] > 0 and atoms[i, 0] in (I_N, I_O):
            hetero.append((i, site[i]))
            total += site[i]
    return groups, contacts, hetero, total


@njit(cache=True, inline="always")
def _inside(lo, hi, atom):
    bits = lo if atom < 64 else hi
    return ((bits >> np.uint64(atom % 64)) & np.uint64(1)) != 0


@njit(cache=True, nogil=True)
def summarize(row, lo, hi, ends, cuts, site, changed, motifs):
    """Orient each severed bond by the retained fragment mask."""
    groups, contacts, hetero, total = motifs
    row[:] = 0
    n = len(cuts)
    for k in cuts:
        a, b = ends[k]
        if not _inside(lo, hi, a):
            a, b = b, a
        row[0] += changed[k] / n
        row[1] += site[a] / n
        row[2] += site[b] / n
    for atom, weight in hetero:
        if _inside(lo, hi, atom):
            row[3] += weight / total
    for a, b, distance, weight in contacts:
        donor_in, acceptor_in = _inside(lo, hi, a), _inside(lo, hi, b)
        if donor_in and acceptor_in:
            z = 6 + int(distance > 3)
        elif donor_in != acceptor_in:
            z = 4 + int(donor_in)
        else:
            continue
        row[z] = max(row[z], 2 * weight / distance)
    for kind, a, b, c, weight in groups:
        if _inside(lo, hi, a) and _inside(lo, hi, b) and _inside(lo, hi, c):
            row[8 + kind] = max(row[8 + kind], weight)
