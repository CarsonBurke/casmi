"""Combinatorial bond-cleavage fragments of a molecular graph.

A fragment is a connected heavy-atom subset S whose boundary (bonds with exactly one endpoint in S)
has at most K bonds. Every such S is produced by deleting exactly its boundary bonds, so enumerating
bond subsets B with |B| <= K and keeping the components whose boundary equals B yields each fragment
exactly once. Ring cleavages cost two cuts, chain cleavages one.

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


@njit(cache=True)
def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(cache=True)
def _components_with_boundary(n, bu, bv, removed, n_removed, parent, comp_lo, comp_hi, out_lo, out_hi, out_cuts, out_cut_idx, count, max_k):
    for i in range(n):
        parent[i] = i
    m = len(bu)
    for b in range(m):
        if removed[b]:
            continue
        ra = _find(parent, bu[b])
        rb = _find(parent, bv[b])
        if ra != rb:
            parent[ra] = rb
    for i in range(n):
        comp_lo[i] = 0
        comp_hi[i] = 0
    for i in range(n):
        r = _find(parent, i)
        if i < 64:
            comp_lo[r] |= np.uint64(1) << np.uint64(i)
        else:
            comp_hi[r] |= np.uint64(1) << np.uint64(i - 64)
    # Collect removed bond indices.
    cut = np.empty(n_removed, np.int64)
    k = 0
    for b in range(m):
        if removed[b]:
            cut[k] = b
            k += 1
    for r in range(n):
        if parent[r] != r:
            continue
        lo = comp_lo[r]
        hi = comp_hi[r]
        ok = True
        for t in range(n_removed):
            b = cut[t]
            ina = _find(parent, bu[b]) == r
            inb = _find(parent, bv[b]) == r
            if ina == inb:  # both inside (ring bond not on the boundary) or both outside
                ok = False
                break
        if not ok:
            continue
        if count >= len(out_lo):
            return count, True
        out_lo[count] = lo
        out_hi[count] = hi
        out_cuts[count] = n_removed
        for t in range(max_k):
            out_cut_idx[count, t] = cut[t] if t < n_removed else -1
        count += 1
    return count, False


@njit(cache=True)
def enumerate_fragments(n, bu, bv, max_k, max_fragments):
    """Return (lo, hi, n_cuts, cut_bond_idx, overflowed) for all fragments with boundary size <= max_k."""
    m = len(bu)
    out_lo = np.zeros(max_fragments, np.uint64)
    out_hi = np.zeros(max_fragments, np.uint64)
    out_cuts = np.zeros(max_fragments, np.int8)
    out_cut_idx = np.full((max_fragments, max(max_k, 1)), -1, np.int16)
    parent = np.empty(n, np.int64)
    comp_lo = np.empty(n, np.uint64)
    comp_hi = np.empty(n, np.uint64)
    removed = np.zeros(m, np.bool_)
    count = 0
    over = False
    count, over = _components_with_boundary(n, bu, bv, removed, 0, parent, comp_lo, comp_hi, out_lo, out_hi, out_cuts, out_cut_idx, count, max_k)
    if max_k >= 1 and not over:
        for a in range(m):
            removed[a] = True
            count, over = _components_with_boundary(n, bu, bv, removed, 1, parent, comp_lo, comp_hi, out_lo, out_hi, out_cuts, out_cut_idx, count, max_k)
            if over:
                break
            if max_k >= 2:
                for b in range(a + 1, m):
                    removed[b] = True
                    count, over = _components_with_boundary(n, bu, bv, removed, 2, parent, comp_lo, comp_hi, out_lo, out_hi, out_cuts, out_cut_idx, count, max_k)
                    if over:
                        break
                    if max_k >= 3:
                        for c in range(b + 1, m):
                            removed[c] = True
                            count, over = _components_with_boundary(n, bu, bv, removed, 3, parent, comp_lo, comp_hi, out_lo, out_hi, out_cuts, out_cut_idx, count, max_k)
                            removed[c] = False
                            if over:
                                break
                    removed[b] = False
                    if over:
                        break
            removed[a] = False
            if over:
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
