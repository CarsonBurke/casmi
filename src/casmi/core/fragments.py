"""Combinatorial bond-cleavage fragments of a molecular graph.

A fragment is a connected heavy-atom subset S whose boundary (bonds with exactly one endpoint in S)
has at most K bonds. Every such S is produced by deleting exactly its boundary bonds, so enumerating
bond subsets B with |B| <= K and keeping the components whose boundary equals B yields each fragment
exactly once. Ring cleavages cost two cuts, chain cleavages one.

A boundary is an edge cut, and edge cuts are exactly the bond sets whose cut-space labels
(`cut_labels`) XOR to zero; sets that fail the test are skipped before their components are computed,
so the work is proportional to the cuts rather than to all bond subsets (identical output).

Atom sets are stored as 128-bit masks (two uint64 words), so molecules are limited to 128 heavy atoms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS

MAX_ATOMS = 128
H_INDEX = ELEMENT_INDEX["H"]


@dataclass(frozen=True)
class MolGraph:
    elements: np.ndarray  # (n,) int8 element index
    hydrogens: np.ndarray  # (n,) int8 total H on each heavy atom
    charges: np.ndarray  # (n,) int8 formal charge
    bonds: np.ndarray  # (m, 2) int16 atom indices
    bond_types: np.ndarray  # (m,) int8: 1 single, 2 double, 3 triple, 4 aromatic
    bond_in_ring: np.ndarray  # (m,) bool

    @property
    def n_atoms(self) -> int:
        return len(self.elements)


_BOND_TYPE = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}


def mol_graph(mol: Chem.Mol) -> MolGraph | None:
    n = mol.GetNumAtoms()
    if n == 0 or n > MAX_ATOMS:
        return None
    try:
        elements = np.array([ELEMENT_INDEX[a.GetSymbol()] for a in mol.GetAtoms()], np.int8)
    except KeyError:
        return None
    hydrogens = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], np.int8)
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], np.int8)
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int16).reshape(-1, 2)
    types = np.array([_BOND_TYPE.get(b.GetBondType(), 1) for b in mol.GetBonds()], np.int8)
    ring = np.array([b.IsInRing() for b in mol.GetBonds()], np.bool_)
    return MolGraph(elements, hydrogens, charges, bonds, types, ring)


ONE = np.uint64(1)
# Trailing-zero count of a 64-bit word with one bit set, by de Bruijn multiplication.
DEBRUIJN = np.uint64(0x03F79D71B4CB0A89)
DEBRUIJN_INDEX = np.zeros(64, np.int64)
for _i in range(64):
    DEBRUIJN_INDEX[((1 << _i) * int(DEBRUIJN) % (1 << 64)) >> 58] = _i


@njit(cache=True)
def _adjacency(n, bu, bv):
    """(n, 2) uint64: each atom's neighbours as a 128-bit mask."""
    adj = np.zeros((n, 2), np.uint64)
    for b in range(len(bu)):
        u, v = bu[b], bv[b]
        adj[u, v >> 6] |= ONE << np.uint64(v & 63)
        adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    return adj


@njit(cache=True)
def _flood(adj, s):
    """The component of atom s, as two mask words, by breadth-first expansion of word-parallel frontiers."""
    c0 = ONE << np.uint64(s & 63) if s < 64 else np.uint64(0)
    c1 = np.uint64(0) if s < 64 else ONE << np.uint64(s & 63)
    f0, f1 = c0, c1
    while f0 | f1:
        n0, n1 = np.uint64(0), np.uint64(0)
        while f0:
            low = f0 & (~f0 + ONE)
            a = DEBRUIJN_INDEX[(low * DEBRUIJN) >> np.uint64(58)]
            n0 |= adj[a, 0]
            n1 |= adj[a, 1]
            f0 ^= low
        while f1:
            low = f1 & (~f1 + ONE)
            a = DEBRUIJN_INDEX[(low * DEBRUIJN) >> np.uint64(58)] + 64
            n0 |= adj[a, 0]
            n1 |= adj[a, 1]
            f1 ^= low
        f0, f1 = n0 & ~c0, n1 & ~c1
        c0 |= f0
        c1 |= f1
    return c0, c1


@njit(cache=True)
def _cut_components(n, adj, bu, bv, cut, k, out_lo, out_hi, out_cuts, out_cut_idx, count):
    """Appends the components left by deleting bonds cut[:k] whose boundary is all of them (k = 0: every
    component). Only components holding an endpoint of a deleted bond can qualify, so only those are
    flooded, from each endpoint in turn. Returns the new count and whether the output was full."""
    for t in range(k):
        u, v = bu[cut[t]], bv[cut[t]]
        adj[u, v >> 6] &= ~(ONE << np.uint64(v & 63))
        adj[v, u >> 6] &= ~(ONE << np.uint64(u & 63))
    seen0, seen1 = np.uint64(0), np.uint64(0)
    over = False
    for i in range(n if k == 0 else 2 * k):
        x = i if k == 0 else (bu[cut[i >> 1]] if i % 2 == 0 else bv[cut[i >> 1]])
        if ((seen0 if x < 64 else seen1) >> np.uint64(x & 63)) & ONE:
            continue
        c0, c1 = _flood(adj, x)
        seen0 |= c0
        seen1 |= c1
        ok = True
        for t in range(k):
            u, v = bu[cut[t]], bv[cut[t]]
            inu = ((c0 if u < 64 else c1) >> np.uint64(u & 63)) & ONE
            inv = ((c0 if v < 64 else c1) >> np.uint64(v & 63)) & ONE
            if inu == inv:  # both inside (a bond within the fragment) or both outside
                ok = False
                break
        if not ok:
            continue
        if count >= len(out_lo):
            over = True
            break
        out_lo[count], out_hi[count], out_cuts[count] = c0, c1, k
        for t in range(out_cut_idx.shape[1]):
            out_cut_idx[count, t] = cut[t] if t < k else -1
        count += 1
    for t in range(k):
        u, v = bu[cut[t]], bv[cut[t]]
        adj[u, v >> 6] |= ONE << np.uint64(v & 63)
        adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    return count, over


@njit(cache=True)
def _splitmix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def cut_labels(n, bu, bv):
    """64-bit label per bond such that the labels of every edge cut XOR to zero, and those of any other
    bond set do with probability 2^-64. Over a spanning forest, each non-tree bond gets a pseudo-random
    label and each tree bond the XOR of the labels of the non-tree bonds whose cycles pass through it
    (for tree bond (parent, c): those with exactly one endpoint in c's subtree). Bridges get 0."""
    m = len(bu)
    deg = np.zeros(n + 1, np.int64)
    for b in range(m):
        deg[bu[b] + 1] += 1
        deg[bv[b] + 1] += 1
    start = np.cumsum(deg)
    fill = start[:-1].copy()
    nbr = np.empty(2 * m, np.int64)
    nbr_bond = np.empty(2 * m, np.int64)
    for b in range(m):
        nbr[fill[bu[b]]], nbr_bond[fill[bu[b]]] = bv[b], b
        fill[bu[b]] += 1
        nbr[fill[bv[b]]], nbr_bond[fill[bv[b]]] = bu[b], b
        fill[bv[b]] += 1
    up = np.full(n, -1, np.int64)  # each vertex's tree bond to its parent (-1: a root)
    seen = np.zeros(n, np.bool_)
    order = np.empty(n, np.int64)
    tree = np.zeros(m, np.bool_)
    t = 0
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        order[t] = root
        head, t = t, t + 1
        while head < t:
            a = order[head]
            head += 1
            for j in range(start[a], start[a + 1]):
                if not seen[nbr[j]]:
                    seen[nbr[j]] = True
                    up[nbr[j]] = nbr_bond[j]
                    tree[nbr_bond[j]] = True
                    order[t] = nbr[j]
                    t += 1
    label = np.zeros(m, np.uint64)
    acc = np.zeros(n, np.uint64)
    for b in range(m):
        if not tree[b]:
            label[b] = _splitmix64(np.uint64(b))
            acc[bu[b]] ^= label[b]
            acc[bv[b]] ^= label[b]
    for i in range(n - 1, -1, -1):  # children before parents (reverse BFS order)
        c = order[i]
        e = up[c]
        if e >= 0:
            label[e] = acc[c]
            acc[bu[e] if bv[e] == c else bv[e]] ^= acc[c]
    return label


@njit(cache=True)
def _first_subset(cut, k):
    for t in range(k):
        cut[t] = t


@njit(cache=True)
def _next_subset(cut, k, m):
    """Advances cut[:k] to the next k-subset of range(m) in lexicographic order; False after the last."""
    t = k - 1
    while t >= 0 and cut[t] == m - k + t:
        t -= 1
    if t < 0:
        return False
    cut[t] += 1
    for j in range(t + 1, k):
        cut[j] = cut[j - 1] + 1
    return True


@njit(cache=True)
def _xor(label, cut, k):
    x = np.uint64(0)
    for t in range(k):
        x ^= label[cut[t]]
    return x


@njit(cache=True)
def _bridge_component(cut, k, bu, side):
    """The component bounded by exactly the bridges cut[:k] (k >= 2), as two mask words, or (0, 0) if there
    is none. Each bridge splits the molecule in two sides (side[b, 0]: bu[b]'s, side[b, 1]: bv[b]'s);
    the component is the intersection, over the bridges, of the side holding all the others, and exists
    only if each bridge has the others on one side."""
    c0, c1 = ~np.uint64(0), ~np.uint64(0)
    for t in range(k):
        r = cut[t]
        which = -1
        for j in range(k):
            if j == t:
                continue
            x = bu[cut[j]]  # a bridge's endpoints are on one side of any other bridge
            w = 0 if ((side[r, 0, x >> 6] >> np.uint64(x & 63)) & ONE) else 1
            if which == -1:
                which = w
            elif w != which:
                return np.uint64(0), np.uint64(0)
        c0 &= side[r, which, 0]
        c1 &= side[r, which, 1]
    return c0, c1


@njit(cache=True)
def enumerate_fragments(n, bu, bv, max_k, max_fragments):
    """Return (lo, hi, n_cuts, cut_bond_idx, overflowed) for all fragments with boundary size <= max_k:
    by cut size, then by cut bonds in index order. Overflowed: there are more than max_fragments (the
    first max_fragments are returned).

    Bond sets whose cut-space labels do not XOR to zero cannot be a boundary and are skipped. A set of
    bridges (label 0) bounds at most one fragment, given by the bridges' sides (`_bridge_component`);
    any other set's fragments are found by flooding from its bonds' endpoints (`_cut_components`).

    Cached callers in other modules (`casmi.inverse.fragments`) hold compiled copies of this function,
    and numba does not invalidate them when this file changes: delete their cache files after editing."""
    m = len(bu)
    adj = _adjacency(n, bu, bv)
    label = cut_labels(n, bu, bv)
    zero = np.uint64(0)
    cut = np.zeros(max(max_k, 1), np.int64)
    # Capacity: a k-cut leaves at most k + 1 components, and no cut at most n.
    bound = n
    for k in range(1, min(max_k, m) + 1):
        _first_subset(cut, k)
        while True:
            if _xor(label, cut, k) == zero:
                bound += k + 1
            if not _next_subset(cut, k, m):
                break
    cap = min(bound, max_fragments)
    out_lo, out_hi = np.empty(cap, np.uint64), np.empty(cap, np.uint64)
    out_cuts, out_cut_idx = np.empty(cap, np.int8), np.empty((cap, max(max_k, 1)), np.int16)
    count, over = _cut_components(n, adj, bu, bv, cut, 0, out_lo, out_hi, out_cuts, out_cut_idx, 0)
    # Each bridge's two sides (bu's, then bv's), by flooding without it.
    side = np.zeros((m, 2, 2), np.uint64)
    if max_k >= 2:
        for b in range(m):
            if label[b] != zero:
                continue
            u, v = bu[b], bv[b]
            adj[u, v >> 6] &= ~(ONE << np.uint64(v & 63))
            adj[v, u >> 6] &= ~(ONE << np.uint64(u & 63))
            side[b, 0, 0], side[b, 0, 1] = _flood(adj, u)
            side[b, 1, 0], side[b, 1, 1] = _flood(adj, v)
            adj[u, v >> 6] |= ONE << np.uint64(v & 63)
            adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    for k in range(1, min(max_k, m) + 1):
        if over:
            break
        _first_subset(cut, k)
        while True:
            if _xor(label, cut, k) == zero:
                bridges = True
                for t in range(k):
                    bridges &= label[cut[t]] == zero
                if bridges and k >= 2:
                    c0, c1 = _bridge_component(cut, k, bu, side)
                    if c0 | c1:
                        if count >= cap:
                            over = True
                            break
                        out_lo[count], out_hi[count], out_cuts[count] = c0, c1, k
                        for t in range(out_cut_idx.shape[1]):
                            out_cut_idx[count, t] = cut[t] if t < k else -1
                        count += 1
                else:
                    count, over = _cut_components(n, adj, bu, bv, cut, k, out_lo, out_hi, out_cuts, out_cut_idx, count)
                    if over:
                        break
            if not _next_subset(cut, k, m):
                break
    return out_lo[:count], out_hi[:count], out_cuts[:count], out_cut_idx[:count], over


@njit(cache=True)
def fragment_formulas(lo, hi, elements, hydrogens, n_elements, h_index):
    """Element-count vectors (including H) of each fragment's neutral atom set."""
    nf = len(lo)
    n = len(elements)
    out = np.zeros((nf, n_elements), np.int16)
    for f in range(nf):
        for i in range(n):
            inside = (lo[f] >> np.uint64(i)) & np.uint64(1) if i < 64 else (hi[f] >> np.uint64(i - 64)) & np.uint64(1)
            if inside:
                out[f, elements[i]] += 1
                out[f, h_index] += hydrogens[i]
    return out


@dataclass(frozen=True)
class Fragments:
    lo: np.ndarray  # (F,) uint64
    hi: np.ndarray  # (F,) uint64
    n_cuts: np.ndarray  # (F,) int8
    cut_bonds: np.ndarray  # (F, K) int16, -1 padded
    formulas: np.ndarray  # (F, n_elements) int16, neutral atom set incl. H
    masses: np.ndarray  # (F,) float64 neutral atom-set mass
    overflowed: bool


def fragment(graph: MolGraph, max_k: int = 3, max_fragments: int = 1 << 15) -> Fragments:
    bu = graph.bonds[:, 0].astype(np.int64)
    bv = graph.bonds[:, 1].astype(np.int64)
    lo, hi, n_cuts, cut_idx, over = enumerate_fragments(graph.n_atoms, bu, bv, max_k, max_fragments)
    formulas = fragment_formulas(lo, hi, graph.elements.astype(np.int64), graph.hydrogens.astype(np.int64), len(ELEMENTS), H_INDEX)
    masses = formulas.astype(np.float64) @ ELEMENT_MASSES
    return Fragments(lo, hi, n_cuts, cut_idx, formulas, masses, bool(over))


def atom_mask(frags: Fragments, n_atoms: int) -> np.ndarray:
    """(F, n_atoms) boolean membership matrix."""
    bits = np.arange(n_atoms)
    lo_bits = (frags.lo[:, None] >> np.minimum(bits, 63).astype(np.uint64)[None, :]) & np.uint64(1)
    hi_bits = (frags.hi[:, None] >> np.maximum(bits - 64, 0).astype(np.uint64)[None, :]) & np.uint64(1)
    return np.where(bits[None, :] < 64, lo_bits, hi_bits).astype(bool)
