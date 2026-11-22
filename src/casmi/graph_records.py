"""A structure's graph record, the byte form `casmi.molgraph`'s cache holds and its graph tower reads, and the
functions a graph cache's worker processes run to compute records (`encode`, `_graph_chunk`) or pack them from the
shared drawn graphs (`_drawn_chunk`).

Apart from `casmi.molgraph` (which re-exports it) so that what computes records imports numpy, numba and RDKit only,
not torch: a cache's workers import the module their task function lives in, and `casmi.molgraph` (torch, through
`casmi.forward.data`) cost each of them 426 MB (USS) where this costs 70 (`scripts/servefast/worker_cost.py`).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.cache import CSRCache
from casmi.chem import ELEMENT_INDEX
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT, atom_features, bond_features

MAX_ATOMS = 128
HEADER = 3  # atoms (uint8), bonds (uint16, little-endian)
# Bond slots per token of a row. A row overflows only if its molecules' bonds exceed 3 per token (global tokens
# included), an average heavy-atom degree above 6: none in chemistry (ferrocene's iron has 10 bonds, its average 3.6).
BONDS_PER_TOKEN = 3
EMPTY = np.zeros(HEADER, np.uint8)


def encode(smiles: str) -> np.ndarray:
    """One structure's byte record (`EMPTY` if it has no usable graph)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 0 < mol.GetNumAtoms() <= MAX_ATOMS or any(a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
        return EMPTY
    bonds, bfeat = bond_features(mol)
    n, m = mol.GetNumAtoms(), len(bonds)
    return np.concatenate([np.array([n, m & 0xFF, m >> 8], np.uint8), atom_features(mol).astype(np.uint8).ravel(),
                           bonds.astype(np.uint8).ravel(), bfeat.astype(np.uint8).ravel()])


def _graph_chunk(smiles: list[str]) -> tuple[np.ndarray, None, np.ndarray]:
    parts = [encode(s) for s in smiles]
    return np.concatenate(parts), None, np.array([len(p) for p in parts], np.int64)


@cache
def _drawn_columns(path: Path) -> dict[str, np.ndarray]:
    """The immutable prefix for this append, mapped once per worker."""
    from casmi.structure.graph import GROUPS

    return {name: np.asarray(col) for name, col in CSRCache(path, None, GROUPS).columns().items()}


def _drawn_chunk(task: tuple[Path, np.ndarray, list[str]]) -> tuple[dict, dict]:
    from casmi.structure.graph import CHARGE, HS

    path, rows, missing = task
    data = _drawn_columns(path)
    known = rows >= 0
    records, lengths = _pack_drawn(rows if not missing else rows[known], data["atom"], data["atom_off"], data["bond"],
                                   data["bond_feat"], data["bond_off"], HS, CHARGE)
    if missing:
        new, _, new_lengths = _graph_chunk(missing)
        sizes = np.empty(len(rows), np.int64)
        sizes[known], sizes[~known] = lengths, new_lengths
        records = _interleave_graph_records(records, new, sizes, known)
        lengths = sizes
    return {"idx": records}, {"off": lengths}


@njit(cache=True)
def _interleave_graph_records(known, missing, lengths, use_known):
    output = np.empty(lengths.sum(), np.uint8)
    k = m = start = 0
    for i, length in enumerate(lengths):
        if use_known[i]:
            output[start : start + length] = known[k : k + length]
            k += length
        else:
            output[start : start + length] = missing[m : m + length]
            m += length
        start += length
    return output


@njit(cache=True)
def _pack_drawn(rows, atom, atom_off, bond, bond_feat, bond_off, hydrogens, charge):
    lengths = HEADER + N_ATOM_FEAT * (atom_off[rows + 1] - atom_off[rows])
    lengths += (2 + N_BOND_FEAT) * (bond_off[rows + 1] - bond_off[rows])
    records = np.empty(lengths.sum(), np.uint8)
    at = 0
    for row in rows:
        a0, a1 = atom_off[row], atom_off[row + 1]
        b0, b1 = bond_off[row], bond_off[row + 1]
        n, m = a1 - a0, b1 - b0
        records[at : at + HEADER] = (n, m & 0xFF, m >> 8)
        at += HEADER
        for a in range(a0, a1):
            for f in range(N_ATOM_FEAT):
                records[at + f] = atom[a, f]
            records[at + hydrogens] = min(atom[a, hydrogens], 4)
            records[at + charge] = min(max(atom[a, charge], -2), 2) + 2
            at += N_ATOM_FEAT
        for b in range(b0, b1):
            records[at : at + 2] = bond[b]
            at += 2
        for b in range(b0, b1):
            records[at : at + N_BOND_FEAT] = bond_feat[b]
            at += N_BOND_FEAT
    return records, lengths
