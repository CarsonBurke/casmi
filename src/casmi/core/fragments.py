from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.core.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS

MAX_ATOMS = 128
H_INDEX = ELEMENT_INDEX["H"]


@dataclass(frozen=True)
class MolGraph:
    elements: np.ndarray
    hydrogens: np.ndarray
    charges: np.ndarray
    bonds: np.ndarray
    bond_types: np.ndarray
    bond_in_ring: np.ndarray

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
DEBRUIJN = np.uint64(0x03F79D71B4CB0A89)
DEBRUIJN_INDEX = np.zeros(64, np.int64)
for _i in range(64):
    DEBRUIJN_INDEX[((1 << _i) * int(DEBRUIJN) % (1 << 64)) >> 58] = _i


@njit(cache=True)
def _adjacency(n, bu, bv):
    adj = np.zeros((n, 2), np.uint64)
    for b in range(len(bu)):
        u, v = bu[b], bv[b]
        adj[u, v >> 6] |= ONE << np.uint64(v & 63)
        adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    return adj


@njit(cache=True)
def _flood(adj, s):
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
            if inu == inv:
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
    up = np.full(n, -1, np.int64)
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
    for i in range(n - 1, -1, -1):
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
    c0, c1 = ~np.uint64(0), ~np.uint64(0)
    for t in range(k):
        r = cut[t]
        which = -1
        for j in range(k):
            if j == t:
                continue
            x = bu[cut[j]]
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
    m = len(bu)
    adj = _adjacency(n, bu, bv)
    label = cut_labels(n, bu, bv)
    zero = np.uint64(0)
    cut = np.zeros(max(max_k, 1), np.int64)
    ord_l = np.argsort(label, kind="mergesort")
    bound = n
    if max_k >= 1 and m >= 1:
        for i in range(m):
            if label[ord_l[i]] == zero:
                bound += 2
            else:
                break
    if max_k >= 2 and m >= 2:
        i = 0
        while i < m:
            v = label[ord_l[i]]
            j = i + 1
            while j < m and label[ord_l[j]] == v:
                j += 1
            run = j - i
            if run >= 2:
                bound += (run * (run - 1) // 2) * (1 if v == zero else 3)
            i = j
    for k in range(3, min(max_k, m) + 1):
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
    side = np.zeros((m, 2, 2), np.uint64)
    n_bridges = 0
    while n_bridges < m and label[ord_l[n_bridges]] == zero:
        n_bridges += 1
    if max_k >= 2 and n_bridges > 0:
        for i in range(n_bridges):
            b = ord_l[i]
            u, v = bu[b], bv[b]
            adj[u, v >> 6] &= ~(ONE << np.uint64(v & 63))
            adj[v, u >> 6] &= ~(ONE << np.uint64(u & 63))
            side[b, 0, 0], side[b, 0, 1] = _flood(adj, u)
            side[b, 1, 0], side[b, 1, 1] = _flood(adj, v)
            adj[u, v >> 6] |= ONE << np.uint64(v & 63)
            adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    if max_k >= 1 and m >= 1 and not over:
        for i in range(n_bridges):
            b = ord_l[i]
            if max_k >= 2:
                for s in range(2):
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = side[b, s, 0], side[b, s, 1], 1
                    out_cut_idx[count, 0] = b
                    for t in range(1, out_cut_idx.shape[1]):
                        out_cut_idx[count, t] = -1
                    count += 1
                if over:
                    break
            else:
                cut[0] = b
                count, over = _cut_components(n, adj, bu, bv, cut, 1, out_lo, out_hi, out_cuts, out_cut_idx, count)
                if over:
                    break
    if max_k >= 2 and m >= 2 and not over:
        for a in range(n_bridges):
            if over:
                break
            b0 = ord_l[a]
            cut[0] = b0
            for c in range(a + 1, n_bridges):
                b1 = ord_l[c]
                cut[1] = b1
                c0, c1 = _bridge_component(cut, 2, bu, side)
                if c0 | c1:
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = c0, c1, 2
                    out_cut_idx[count, 0] = b0
                    out_cut_idx[count, 1] = b1
                    for t in range(2, out_cut_idx.shape[1]):
                        out_cut_idx[count, t] = -1
                    count += 1
        i = n_bridges
        while i < m and not over:
            v = label[ord_l[i]]
            j = i + 1
            while j < m and label[ord_l[j]] == v:
                j += 1
            for a in range(i, j):
                if over:
                    break
                cut[0] = ord_l[a]
                for c in range(a + 1, j):
                    cut[1] = ord_l[c]
                    count, over = _cut_components(n, adj, bu, bv, cut, 2, out_lo, out_hi, out_cuts, out_cut_idx, count)
                    if over:
                        break
            i = j
    for k in range(3, min(max_k, m) + 1):
        if over:
            break
        _first_subset(cut, k)
        while True:
            if _xor(label, cut, k) == zero:
                bridges = True
                for t in range(k):
                    bridges &= label[cut[t]] == zero
                if bridges:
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
    lo: np.ndarray
    hi: np.ndarray
    n_cuts: np.ndarray
    cut_bonds: np.ndarray
    formulas: np.ndarray
    masses: np.ndarray
    overflowed: bool


def fragment(graph: MolGraph, max_k: int = 3, max_fragments: int = 1 << 15) -> Fragments:
    bu = graph.bonds[:, 0].astype(np.int64)
    bv = graph.bonds[:, 1].astype(np.int64)
    lo, hi, n_cuts, cut_idx, over = enumerate_fragments(graph.n_atoms, bu, bv, max_k, max_fragments)
    formulas = fragment_formulas(lo, hi, graph.elements.astype(np.int64), graph.hydrogens.astype(np.int64), len(ELEMENTS), H_INDEX)
    masses = formulas.astype(np.float64) @ ELEMENT_MASSES
    return Fragments(lo, hi, n_cuts, cut_idx, formulas, masses, bool(over))


def atom_mask(frags: Fragments, n_atoms: int) -> np.ndarray:
    bits = np.arange(n_atoms)
    lo_bits = (frags.lo[:, None] >> np.minimum(bits, 63).astype(np.uint64)[None, :]) & np.uint64(1)
    hi_bits = (frags.hi[:, None] >> np.maximum(bits - 64, 0).astype(np.uint64)[None, :]) & np.uint64(1)
    return np.where(bits[None, :] < 64, lo_bits, hi_bits).astype(bool)
