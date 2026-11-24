"""A structure's graph record, the byte form `casmi.molgraph`'s cache holds and its graph tower reads, made from
the structure's drawn graph (`record_from_drawn`), and the cache that holds them (`GraphCache`, `graph_cache`).

Apart from `casmi.molgraph` (which re-exports it) so that what computes records imports numpy, numba and RDKit only,
not torch: a cache's workers import the module their task function lives in, and `casmi.molgraph` (torch, through
`casmi.forward.data`) cost each of them 426 MB (USS) where this costs 70 (`scripts/servefast/worker_cost.py`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from casmi.cache import CACHE, CSRCache, FingerprintCache
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT

MAX_ATOMS = 128
HEADER = 3  # atoms (uint8), bonds (uint16, little-endian)
# Bond slots per token of a row. A row overflows only if its molecules' bonds exceed 3 per token (global tokens
# included), an average heavy-atom degree above 6: none in chemistry (ferrocene's iron has 10 bonds, its average 3.6).
BONDS_PER_TOKEN = 3
EMPTY = np.zeros(HEADER, np.uint8)


def record_from_drawn(atoms: np.ndarray, bonds: np.ndarray, feats: np.ndarray) -> np.ndarray:
    """The record of the structure whose drawn graph (`casmi.structure.graph.drawn_graph`) this is: n, m (uint16,
    little-endian), its atoms clipped as `casmi.molstore.atom_features` clips them (n x 9), bonds (m x 2), bond
    features (m x 3), as bytes; `EMPTY` for a structure without a graph (unparsable, no atoms or more than
    `MAX_ATOMS`, an element outside `casmi.chem.ELEMENTS`)."""
    from casmi.structure.graph import clipped

    n, m = len(atoms), len(bonds)
    if n == 0:
        return EMPTY
    return np.concatenate([np.array([n, m & 0xFF, m >> 8], np.uint8), clipped(atoms).astype(np.uint8).ravel(),
                           bonds.astype(np.uint8).ravel(), feats.astype(np.uint8).ravel()])


def encode(smiles: str) -> np.ndarray:
    """A SMILES's record (`record_from_drawn` of its drawn graph, from one parse), as the store holds it."""
    from rdkit import Chem, RDLogger

    from casmi.structure.graph import drawn_graph

    RDLogger.DisableLog("rdApp.*")
    return record_from_drawn(*drawn_graph(Chem.MolFromSmiles(smiles)))


class GraphCache(FingerprintCache):
    """The inverse's graph records, made by `casmi.structure.featurise` (`rows` is its `ensure`): from the drawn
    store's graph where it holds the structure, else from one parse (which then fills the drawn store too, once it
    holds its database rows)."""

    def __init__(self, root: Path, drawn: CSRCache):
        super().__init__(root, None, idx_dtype=np.uint8, val_dtype=None)
        self.drawn = drawn

    def rows(self, smiles, workers: int = 20, chunk: int | None = None, commit_rows: int = 1 << 20) -> np.ndarray:
        """Store row of every entry of `smiles`, appending the records it lacks."""
        from casmi.structure import featurise

        return featurise.store_rows(self, "molgraph", smiles, workers, chunk, commit_rows)


def graph_cache(cache_root: Path | None = None) -> GraphCache:
    """Graph records cached across runs; the name pins the record layout and the feature definitions."""
    from casmi.structure.graph import graph_cache as drawn_cache

    root = CACHE if cache_root is None else cache_root / CACHE.name
    drawn = drawn_cache() if cache_root is None else drawn_cache(cache_root)
    return GraphCache(root / f"molgraph_a{N_ATOM_FEAT}_b{N_BOND_FEAT}_max{MAX_ATOMS}", drawn)
