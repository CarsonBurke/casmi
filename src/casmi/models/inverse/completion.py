"""Open rooted graph completion from a spectrum's learned Morgan coordinates.

For each prospective residual atom the messages that cross the new bond in a
radius-two environment depend on the retained root and its immediate neighbours.
Evaluate only those residual environments before spending an entire graph call.
The final score is always the original all-channel molecular energy.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.structure.certify import BOND_LABELS, csr_of
from casmi.structure.pickled import M32, ONE, U32, _combine, _u32

RING = 1 << 18
PORT = 1 << 20
H = 1 << 13
METHYL = np.array([1, 6 + 16 * 256 + 3 * H + PORT], dtype=np.int32)
ARMS = ("conditioned", "methyl", "retrieve")


@njit(cache=True)
def graph(code):
    """Decode a rooted bridge half, keeping the occupied valence at its open port."""
    n = code[0]
    labels = code[1 : n + 1].astype(np.int64)
    root = np.flatnonzero(labels & PORT)
    if len(root) != 1:
        raise ValueError("residual must expose exactly one port")
    labels[root[0]] -= PORT
    raw = code[n + 1 :].astype(np.int64)
    edges = np.empty((len(raw), 2), np.int64)
    edges[:, 0] = raw // BOND_LABELS // n
    edges[:, 1] = raw // BOND_LABELS % n
    return labels, edges, raw % BOND_LABELS, root[0]


@njit(cache=True)
def _atoms(labels, off, root):
    bits = np.empty(len(labels), np.uint64)
    for i, value in enumerate(labels):
        hs = (value >> 13) & 31
        charge = ((value >> 8) & 31) - 16
        degree = off[i + 1] - off[i] + (i == root)
        h = _combine(np.uint64(0), np.uint64(value & 255))
        h = _combine(h, np.uint64(degree + hs))
        h = _combine(h, np.uint64(hs))
        h = _combine(h, _u32(charge))
        h = _combine(h, np.uint64(0))
        bits[i] = _combine(h, ONE) if value & RING else h
    return bits


@njit(cache=True)
def _invariant(layer, center, neighbors):
    """Sorted (bond order, neighbor hash) messages in the fitted Morgan basis."""
    h = _combine(np.uint64(layer), center)
    # All messages are local (typical degree 1–4).
    for i in range(1, len(neighbors)):
        item = neighbors[i]
        j = i
        while j > 0 and neighbors[j - 1] > item:
            neighbors[j] = neighbors[j - 1]
            j -= 1
        neighbors[j] = item
    for x in neighbors:
        h = _combine(h, _combine(_combine(np.uint64(0), x >> U32), x & M32))
    return h


@njit(cache=True)
def context(code):
    """Everything crossing a retained single bond up to radius two."""
    labels, ends, order, root = graph(code)
    order[order == 4] = 12
    off, nbr, bond = csr_of(len(labels), ends, order)
    atoms = _atoms(labels, off, root)
    out = np.empty(off[root + 1] - off[root] + 1, np.uint64)
    out[0] = atoms[root]
    for i in range(1, len(out)):
        e = off[root] + i - 1
        out[i] = (np.uint64(bond[e]) << U32) | atoms[nbr[e]]
    return out


@njit(cache=True)
def residual_evidence(labels, edges, orders, root, retained, blind, query):
    """Two sparse likelihoods in the same spectrum, with real and methyl boundary conditions.

    Pool each distinct bit once and divide by square root support, as in
    the explicit cosine. Count residual-centered environments plus the
    retained root's first crossing environment. A terminal leaf's radius
    two is the neighbour's radius one and is excluded. Equal-radius
    redundant ring environments need not be exact in this search proxy.
    """
    n = len(labels)
    off, nbr, order = csr_of(n, edges, orders)
    order[order == 4] = 12
    atoms = _atoms(labels, off, root)
    occupied = np.zeros(2048, np.uint8)
    messages = np.empty(max(len(blind), len(retained), np.diff(off).max() + 1), np.uint64)
    first = np.empty(n, np.uint64)
    values = np.empty(2, np.float64)
    for mode in range(2):
        side = retained if mode == 0 else blind
        mask = np.uint8(1 << mode)
        messages[0] = (ONE << U32) | atoms[root]
        messages[1 : len(side)] = side[1:]
        boundary = _invariant(0, side[0], messages[: len(side)])
        addr = np.int64(boundary & np.uint64(2047))
        occupied[addr] |= mask
        value = np.float64(query[addr])
        count = 1
        for layer in range(2):
            current = atoms if layer == 0 else first
            for i in range(n):
                degree = off[i + 1] - off[i] + (i == root)
                if layer == 0:
                    addr = np.int64(atoms[i] & np.uint64(2047))
                    if not (occupied[addr] & mask):
                        occupied[addr] |= mask
                        value += query[addr]
                        count += 1
                elif degree == 1:
                    continue
                for e in range(off[i], off[i + 1]):
                    messages[e - off[i]] = (np.uint64(order[e]) << U32) | current[nbr[e]]
                if i == root:
                    messages[degree - 1] = (ONE << U32) | (side[0] if layer == 0 else boundary)
                h = _invariant(layer, current[i], messages[:degree])
                if layer == 0:
                    first[i] = h
                addr = np.int64(h & np.uint64(2047))
                if not (occupied[addr] & mask):
                    occupied[addr] |= mask
                    value += query[addr]
                    count += 1
        values[mode] = value / np.sqrt(count)
    return values


@njit(cache=True)
def _connected(start, off, nbr, edge, skip, seen, queue):
    seen[:] = False
    seen[start] = True
    queue[0] = start
    i, n = 0, 1
    while i < n:
        v = queue[i]
        i += 1
        for e in range(off[v], off[v + 1]):
            w = nbr[e]
            if edge[e] != skip and not seen[w]:
                queue[n] = w
                seen[w] = True
                n += 1


@njit(cache=True)
def repairs(labels, edges, orders, root, internal):
    """Exchange one residual bond with a hydrogen. Keep ring bonds and the retained half fixed."""
    n = len(labels)
    moves = [(-1, np.int64(0), root, root)]
    moves.pop()
    for dest in range(n):
        if dest != root and ((labels[dest] >> 13) & 31) and ((labels[root] >> 13) & 31) < 31:
            moves.append((-1, np.int64(0), root, dest))
    if internal:
        off, nbr, index = csr_of(n, edges, np.arange(len(edges)))
        seen = np.empty(n, np.bool_)
        queue = np.empty(n, np.int64)
        for j in range(len(edges)):
            if orders[j] != 1:
                continue
            _connected(edges[j, 0], off, nbr, index, j, seen, queue)
            if seen[edges[j, 1]]:
                continue
            for dest in range(n):
                side = 0 if seen[dest] else 1
                old = edges[j, side]
                if dest != old and ((labels[dest] >> 13) & 31) and ((labels[old] >> 13) & 31) < 31:
                    moves.append((j, side, old, dest))
    return moves


@njit(cache=True)
def trial(labels, edges, orders, root, move):
    """Write an uncanonicalized route. The whole graph is certified after search."""
    j, side, old, dest = move
    out = np.empty(len(labels) + len(edges) + 1, np.int32)
    n = len(labels)
    out[0] = n
    out[1 : n + 1] = labels
    out[1 + old] += H
    out[1 + dest] -= H
    out[1 + (dest if j < 0 else root)] += PORT
    for i, (a, b) in enumerate(edges):
        u = dest if i == j and side == 0 else a
        v = dest if i == j and side == 1 else b
        out[n + 1 + i] = (u * n + v) * BOND_LABELS + orders[i]
    return out


@njit(cache=True, nogil=True)
def rank_residuals(key, residuals, lengths, n_rewrite, query):
    """Return actual and root-hidden preferences over an identical residual search."""
    if len(query) != 2048 or not 0 <= n_rewrite <= len(residuals):
        raise ValueError("unexpected residual input")
    retained = context(key)
    blind = context(METHYL)
    options = [residuals[i, : lengths[i]].copy() for i in range(len(residuals))]
    for i in range(n_rewrite):
        labels, edges, orders, root = graph(options[i])
        for move in repairs(labels, edges, orders, root, i == 0):
            options.append(trial(labels, edges, orders, root, move))
    names = np.zeros((len(options), residuals.shape[1]), np.int32)
    sizes = np.empty(len(options), np.int32)
    scores = np.empty((len(options), 2), np.float64)
    for i, opt in enumerate(options):
        sizes[i] = len(opt)
        names[i, : len(opt)] = opt
        labels, edges, orders, root = graph(opt)
        scores[i] = residual_evidence(labels, edges, orders, root, retained, blind, query)
    return names, sizes, scores
