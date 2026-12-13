from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.core.cache import CACHE, FingerprintCache

FP_MORGAN = 4096
FP_MORGAN_RADIUS = 3
FP_PAIR = 2048
FP_TORSION = 1024
FP_DIM = FP_MORGAN + FP_PAIR + FP_TORSION

_GEN = None


def _generators():
    global _GEN
    if _GEN is None:
        _GEN = (
            rdFingerprintGenerator.GetMorganGenerator(radius=FP_MORGAN_RADIUS, fpSize=FP_MORGAN),
            rdFingerprintGenerator.GetAtomPairGenerator(fpSize=FP_PAIR),
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=FP_TORSION),
        )
    return _GEN


EMPTY = (np.zeros(0, np.uint16), np.zeros(0, np.uint8))


def fingerprint(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    return fingerprint_mol(Chem.MolFromSmiles(smiles))


def fingerprint_mol(mol: Chem.Mol | None) -> tuple[np.ndarray, np.ndarray]:
    if mol is None:
        return EMPTY
    dense = np.concatenate([g.GetCountFingerprintAsNumPy(mol) for g in _generators()])
    idx = np.flatnonzero(dense)
    return idx.astype(np.uint16), np.minimum(dense[idx], 255).astype(np.uint8)


def _fp_chunk(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = [fingerprint(x) for x in smiles]
    return (np.concatenate([i for i, _ in parts]), np.concatenate([v for _, v in parts]),
            np.array([len(i) for i, _ in parts], np.int64))


class FpCache(FingerprintCache):
    def __init__(self, root):
        super().__init__(root, None)

    def rows(self, smiles, workers: int = 20, chunk: int | None = None, commit_rows: int = 1 << 20) -> np.ndarray:
        from casmi.core.structure import featurise

        return featurise.store_rows(self, "fp", smiles, workers, chunk, commit_rows)


def fp_cache() -> FpCache:
    return FpCache(CACHE / f"fp_morgan{FP_MORGAN_RADIUS}-{FP_MORGAN}_ap{FP_PAIR}_tt{FP_TORSION}")
