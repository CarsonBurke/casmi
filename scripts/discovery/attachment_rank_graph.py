"""Site equivalence classes and internal pieces independent of an observed attachment."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_MASSES
from casmi.structure.certify import certificate, csr_of
from scripts.discovery.far_proposer import decode
from scripts.discovery.far_proposer_grammar import SITE, require

AROMATIC = 1 << 14
CLASS = 15 | AROMATIC
TOPOLOGY = (
    "degree",
    "degree1",
    "degree2",
    "h1",
    "h2",
    "hetero1",
    "hetero2",
    "hetero3",
    "nitrogen1",
    "oxygen1",
    "pi1",
    "pi2",
    "branch1",
    "branch2",
    "central",
    "terminal",
    "to_hetero",
    "to_aromatic",
    "valence_pi",
    "crowding",
)


def unmark(raw):
    """Remove the root and close its valence. Recompute order before seeing any spectra."""
    root, original, ends, kind = decode(raw)
    if (original[root] >> 8) & 63 != 16:
        return None
    label = original.copy()
    label[root] += 16
    require((label[root] >> 8) & 63 == 16, "hydrogen count overflow")
    cert = certificate(label, *csr_of(len(label), ends, kind))
    require(len(cert), "uncertified neutral core")
    return cert.astype(np.uint32).tobytes(), int(label[root] & CLASS)


@lru_cache(maxsize=8192)
def sites(cap, atom):
    """The exact same alternatives and coordinates for every source root in this class."""
    v = np.frombuffer(cap, np.uint32).astype(np.int64)
    n = int(v[0])
    label = v[1 : n + 1].copy()
    rows, kind = np.divmod(v[n + 1 :], 8)
    ends = np.column_stack(np.divmod(rows, n))
    off, nbr, bond = csr_of(n, ends, kind)
    eligible = ((label & CLASS) == atom) & (((label >> 4) & 15) > 0) & (((label >> 8) & 63) == 16)
    choices = {}
    if eligible.sum() >= 2:
        for site in np.flatnonzero(eligible):
            old = label[site]
            label[site] = (old - 16) | SITE
            code = certificate(label, off, nbr, bond)
            require(len(code), "uncertified attachment")
            choices.setdefault(code.astype(np.uint32).tobytes(), int(site))
            label[site] = old
    keys = tuple(sorted(choices))
    roots = np.array([choices[k] for k in keys], np.int64)
    return keys, roots, label, ends, kind


@njit(cache=True, nogil=True)
def formula(label, open_side=False):
    f = np.zeros(16, np.int64)
    for x in label:
        f[x & 15] += 1
        f[1] += (x >> 4) & 15
    if open_side:
        f[1] -= 1
    return f


@njit(cache=True, nogil=True)
def topology(labels, ends, kind, roots, partner):
    n = len(labels)
    dist = np.full((n, n), n, np.int64)
    pi = np.zeros(n, np.int64)
    for i in range(n):
        dist[i, i] = 0
    for e in range(len(ends)):
        a, b = ends[e, 0], ends[e, 1]
        dist[a, b] = dist[b, a] = 1
        if kind[e] != 1:
            pi[a] += 1
            pi[b] += 1
    for k in range(n):
        for i in range(n):
            for j in range(n):
                dist[i, j] = min(dist[i, j], dist[i, k] + dist[k, j])
    degree = (dist == 1).sum(axis=1)
    width = len(TOPOLOGY)
    out = np.zeros((len(roots), width * 3), np.float32)
    for row, a in enumerate(roots):
        x = out[row]
        h = (labels[a] >> 4) & 15
        x[0], x[1], x[2], x[3], x[4] = degree[a], degree[a] == 1, degree[a] == 2, h == 1, h == 2
        for i in range(n):
            d = dist[a, i]
            if not d:
                continue
            element = labels[i] & 15
            if element and d <= 3:
                x[4 + d] += 1
            if d == 1:
                x[8] += element == 2
                x[9] += element == 3
            if d <= 2:
                x[9 + d] += pi[i] > 0
                x[11 + d] += degree[i] >= 3
            x[14] += 1.0 / (n * d)
            x[15] = max(x[15], d / n)
            if element:
                x[16] = max(x[16], 1.0 / d)
            if labels[i] & AROMATIC:
                x[17] = max(x[17], 1.0 / d)
        x[18] = pi[a]
        x[19] = x[13] * degree[a]
        for k in range(width):
            x[width + k] = x[k] * ((partner & 15) != 0)
            x[2 * width + k] = x[k] * (((partner >> 4) & 15) == 0)
    return out


@njit(cache=True)
def _adjacency(n, ends):
    degree = np.zeros(n, np.int64)
    for a, b in ends:
        degree[a] += 1
        degree[b] += 1
    off = np.zeros(n + 1, np.int64)
    off[1:] = np.cumsum(degree)
    dest, edge = np.empty(2 * len(ends), np.int64), np.empty(2 * len(ends), np.int64)
    for i in range(len(ends)):
        for j in range(2):
            a = ends[i, j]
            degree[a] -= 1
            slot = off[a] + degree[a]
            dest[slot] = ends[i, 1 - j]
            edge[slot] = i
    return off, dest, edge


@njit(cache=True)
def _side(start, adj, skip, skip2, stack):
    off, dest, edge = adj
    nodes = 1 << start
    stack[0] = start
    taken = 0
    size = 1
    while taken < size:
        a = stack[taken]
        taken += 1
        for k in range(off[a], off[a + 1]):
            if edge[k] == skip or edge[k] == skip2:
                continue
            u = dest[k]
            if not (nodes & (1 << u)):
                nodes |= 1 << u
                stack[size] = u
                size += 1
    return nodes


@njit(cache=True, nogil=True)
def pieces(labels, ends, kind):
    """Connected fragments whose boundary is exactly one or two specified bonds.

    Include the middle piece of a chain after two cuts and both sides
    of a two-cut ring opening. Discard pieces detachable by fewer cuts.
    """
    n, m = len(labels), len(ends)
    if n > 63:
        raise ValueError("at most 63 core atoms")
    stack = np.empty(n, np.int64)
    adj = _adjacency(n, ends)
    parts = np.empty((m * (m + 1), 3), np.int64)
    count = 0
    for i in range(m):
        a, b = ends[i, 0], ends[i, 1]
        easy = kind[i] == 1 and ((labels[a] & 15) > 0 or (labels[b] & 15) > 0)
        for j in range(i, m):
            c, d = ends[j, 0], ends[j, 1]
            first = _side(a, adj, i, j, stack)
            if first & (1 << b):
                continue
            for side in range(2):
                comp = first if not side else _side(b, adj, i, j, stack)
                if bool(comp & (1 << c)) == bool(comp & (1 << d)):
                    continue
                parts[count, 0] = comp
                parts[count, 1] = int(i != j)
                parts[count, 2] = easy or (kind[j] == 1 and ((labels[c] & 15) > 0 or (labels[d] & 15) > 0))
                count += 1
    return parts[:count]


@njit(cache=True, nogil=True)
def options(labels, ends, kind, roots, shift):
    """Predict base and retained masses once. Masks index alternative attachment positions."""
    parts = pieces(labels, ends, kind)
    masks = np.empty((2 * len(parts), 4), np.int64)
    masses = np.empty(len(masks), np.float64)
    formulas = np.empty((4 * len(ends), 16), np.int64)
    unique = np.zeros(len(formulas), np.int64)
    nf = count = 0
    all_sites = (1 << len(roots)) - 1
    for inside, two, easy in parts:
        f = np.zeros(16, np.int64)
        for i in range(len(labels)):
            if inside & (1 << i):
                f[labels[i] & 15] += 1
                f[1] += (labels[i] >> 4) & 15
        retain = 0
        for j in range(len(roots)):
            if inside & (1 << roots[j]):
                retain |= 1 << j
        for attached in range(2):
            allowed = retain if attached else all_sites ^ retain
            if not allowed:
                continue
            mass = 0.0
            for k in range(16):
                mass += (f[k] + attached * shift[k]) * ELEMENT_MASSES[k]
            masses[count] = mass
            masks[count, 0], masks[count, 1] = allowed, two
            masks[count, 2], masks[count, 3] = attached, easy
            count += 1
            if two:
                continue
            # Exact integer formulas, unioned across the alternative
            # decompositions. A common formula cannot localize on its own.
            r = 0
            while r < nf:
                same = True
                for k in range(16):
                    if formulas[r, k] != f[k] + attached * shift[k]:
                        same = False
                        break
                if same:
                    break
                r += 1
            if r == nf:
                for k in range(16):
                    formulas[r, k] = f[k] + attached * shift[k]
                nf += 1
            unique[r] |= allowed
    return masses[:count], masks[:count], bool((unique[:nf] == all_sites).all())
