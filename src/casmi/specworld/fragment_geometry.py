"""Read exact cut and cascade geometry from immutable native fragment records."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from numba import njit

from casmi.chem import ELEMENTS
from casmi.molstore import MAX_K, N_BOND_FEAT

PARENT_WIDTH = 4
CUT_EDGE_WIDTH = 2 + N_BOND_FEAT
FRAGMENT_GEOMETRY_FIELDS = ("frag_cuts", "frag_formula", "frag_cut_edges", "frag_parent", "frag_complement")


class FragmentRecord(NamedTuple):
    mask: np.ndarray
    mass: np.ndarray
    counts: np.ndarray
    cuts: np.ndarray
    formula: np.ndarray
    cut_edges: np.ndarray
    parent: np.ndarray
    complement: np.ndarray
    formula_representatives: np.ndarray


@njit(cache=True, nogil=True)
def _cascade_parents(lo, hi, member, cuts, sizes, order):
    """Find nearest strict supersets by scanning the shortest retained-atom posting suffix."""
    n_frag, n_atom = member.shape
    result = np.full((n_frag, PARENT_WIDTH), -1, dtype=np.int16)
    postings = np.empty((n_atom, n_frag), dtype=np.int32)
    ends = np.zeros(n_atom, dtype=np.int32)
    for i, frag in enumerate(order):
        for atom in range(n_atom):
            if member[frag, atom]:
                postings[atom, ends[atom]] = i
                ends[atom] += 1
    sorted_sizes = sizes[order]
    for frag in range(n_frag):
        size = sizes[frag]
        if size == 0 or size == n_atom:
            continue
        first = np.searchsorted(sorted_sizes, size, side="right")
        best_atom, start, best_n = -1, 0, n_frag + 1
        for atom in range(n_atom):
            if member[frag, atom]:
                stop = ends[atom]
                at = np.searchsorted(postings[atom, :stop], first)
                if stop - at < best_n:
                    best_atom, start, best_n = atom, at, stop - at
        n = 0
        for pos in range(start, start + best_n):
            candidate = order[postings[best_atom, pos]]
            if cuts[candidate] <= cuts[frag] and lo[frag] & ~lo[candidate] == 0 and hi[frag] & ~hi[candidate] == 0:
                result[frag, n] = candidate
                n += 1
                if n == PARENT_WIDTH:
                    break
    return result


@njit(cache=True, nogil=True)
def _low_bits(n):
    if n == 64:
        return np.uint64(0xFFFFFFFFFFFFFFFF)
    return (np.uint64(1) << np.uint64(n)) - np.uint64(1)


@njit(cache=True, nogil=True)
def _complement(lo: np.ndarray, hi: np.ndarray, n_atom: int) -> np.ndarray:
    slots = {}
    for i in range(len(lo)):
        words = lo[i], hi[i]
        if words not in slots:
            slots[words] = i
    full_lo = _low_bits(min(n_atom, 64))
    full_hi = _low_bits(max(0, n_atom - 64))
    result = np.empty(len(lo), dtype=np.int16)
    for i in range(len(lo)):
        result[i] = slots.get((full_lo ^ lo[i], full_hi ^ hi[i]), -1)
    return result


def read_fragments(store, row: int, n_atom: int, max_cuts: int, bonds=None) -> FragmentRecord:
    """Resolve packed cut bond IDs against the very same molecule's native bond order."""
    low, high, cuts, cut_ids, formula_ids = store.fragments(row)
    if max_cuts != MAX_K:
        use = cuts <= max_cuts
        low, high, cuts, cut_ids, formula_ids = low[use], high[use], cuts[use], cut_ids[use], formula_ids[use]
    if len(cuts) > np.iinfo(np.int16).max:
        raise ValueError("fragment slots exceed the signed native slot range")
    if n_atom > 128:
        raise ValueError("packed fragment masks can describe up to 128 atoms")
    words = (low, high) if n_atom > 64 else (low,)
    packed = np.stack(words, axis=-1).astype("<u8", copy=False)
    mask = np.ascontiguousarray(np.unpackbits(packed.view(np.uint8), axis=-1, bitorder="little")[:, :n_atom].view(bool))
    counts, masses = store.formula_table(row)
    _, representatives, compact = np.unique(formula_ids, return_index=True, return_inverse=True)
    cut_edges = np.zeros((len(cuts), MAX_K, CUT_EDGE_WIDTH), np.int16)
    cut_edges[..., :2] = -1
    cut_valid = cut_ids >= 0
    if cut_valid.any():
        endpoints, chemistry = store.bond_arrays(row) if bonds is None else bonds
        cut_edges[cut_valid, :2] = endpoints[cut_ids[cut_valid]]
        cut_edges[cut_valid, 2:] = chemistry[cut_ids[cut_valid]]
    sizes = mask.sum(-1, dtype=np.int16)
    order = np.argsort(sizes.astype(np.int32) * (MAX_K + 1) + cuts, kind="stable")
    parents = _cascade_parents(low, high, mask, cuts, sizes, order)
    return FragmentRecord(mask, masses[formula_ids], counts[formula_ids], cuts, compact.astype(np.int32),
                          cut_edges, parents, _complement(low, high, n_atom), representatives.astype(np.int32))


class FragmentBatchArrays:
    """Populate consistent padding for fit, held, DB, and generated packed graphs."""

    def __init__(self, b: int, k: int, f: int, a: int):
        shape = (b, k, f)
        self.mask = np.zeros((*shape, a), bool)
        self.mass = np.zeros(shape, np.float64)
        self.valid = np.zeros(shape, bool)
        self.counts = np.zeros((*shape, len(ELEMENTS)), np.int16)
        self.cuts = np.full(shape, -1, np.int8)
        self.formula = np.full(shape, -1, np.int32)
        self.cut_edges = np.zeros((*shape, MAX_K, CUT_EDGE_WIDTH), np.int16)
        self.cut_edges[..., :2] = -1
        self.parent = np.full((*shape, PARENT_WIDTH), -1, np.int16)
        self.complement = np.full(shape, -1, np.int16)

    def write(self, b: int, k: int, record: FragmentRecord) -> None:
        n_frag, n_atom = record.mask.shape
        at = (b, k, slice(n_frag))
        self.mask[b, k, :n_frag, :n_atom] = record.mask
        self.valid[at] = True
        self.mass[at], self.counts[at] = record.mass, record.counts
        self.cuts[at], self.formula[at], self.cut_edges[at] = record.cuts, record.formula, record.cut_edges
        self.parent[at], self.complement[at] = record.parent, record.complement

    def mol_fields(self, device: torch.device | str | None = None) -> dict[str, torch.Tensor]:
        return {f"frag_{name}": torch.from_numpy(getattr(self, name)).to(device)
                for name in ("mask", "mass", "valid", "cuts", "formula", "cut_edges", "parent", "complement")}
