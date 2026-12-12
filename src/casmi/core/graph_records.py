from __future__ import annotations

from pathlib import Path

import numpy as np

from casmi.core.cache import CACHE, CSRCache, FingerprintCache
from casmi.core.molstore import N_ATOM_FEAT, N_BOND_FEAT

MAX_ATOMS = 128
HEADER = 3
BONDS_PER_TOKEN = 3
EMPTY = np.zeros(HEADER, np.uint8)


def record_from_drawn(atoms: np.ndarray, bonds: np.ndarray, feats: np.ndarray) -> np.ndarray:
    from casmi.core.structure.graph import clipped

    n, m = len(atoms), len(bonds)
    if n == 0:
        return EMPTY
    return np.concatenate([np.array([n, m & 0xFF, m >> 8], np.uint8), clipped(atoms).astype(np.uint8).ravel(),
                           bonds.astype(np.uint8).ravel(), feats.astype(np.uint8).ravel()])


def encode(smiles: str) -> np.ndarray:
    from rdkit import Chem, RDLogger

    from casmi.core.structure.graph import drawn_graph

    RDLogger.DisableLog("rdApp.*")
    return record_from_drawn(*drawn_graph(Chem.MolFromSmiles(smiles)))


class GraphCache(FingerprintCache):
    def __init__(self, root: Path, drawn: CSRCache):
        super().__init__(root, None, idx_dtype=np.uint8, val_dtype=None)
        self.drawn = drawn

    def rows(self, smiles, workers: int = 20, chunk: int | None = None, commit_rows: int = 1 << 20) -> np.ndarray:
        from casmi.core.structure import featurise

        return featurise.store_rows(self, "molgraph", smiles, workers, chunk, commit_rows)


def graph_cache(cache_root: Path | None = None) -> GraphCache:
    from casmi.core.structure.graph import graph_cache as drawn_cache

    root = CACHE if cache_root is None else cache_root / CACHE.name
    drawn = drawn_cache() if cache_root is None else drawn_cache(cache_root)
    return GraphCache(root / f"molgraph_a{N_ATOM_FEAT}_b{N_BOND_FEAT}_max{MAX_ATOMS}", drawn)
