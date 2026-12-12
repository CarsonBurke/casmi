"""The inverse model's molecule fingerprint: sparse concatenated counts of Morgan (r<=3), atom-pair and
topological-torsion features, computed by RDKit.

Apart from `casmi.inverse.model` (which re-exports it) so that what computes fingerprints imports numpy and RDKit
only, not torch: a fingerprint pool's workers import the module that `_fp_chunk` lives in, and torch with the model
would cost each of them seconds and about half a GB.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.cache import CACHE, FingerprintCache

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
    """Sparse concatenated count fingerprint: (feature indices uint16, counts uint8 saturated at 255).

    Unparseable SMILES give an empty fingerprint."""
    return fingerprint_mol(Chem.MolFromSmiles(smiles))


def fingerprint_mol(mol: Chem.Mol | None) -> tuple[np.ndarray, np.ndarray]:
    """`fingerprint` of a parsed molecule (None: unparsable, an empty fingerprint)."""
    if mol is None:
        return EMPTY
    dense = np.concatenate([g.GetCountFingerprintAsNumPy(mol) for g in _generators()])
    idx = np.flatnonzero(dense)
    return idx.astype(np.uint16), np.minimum(dense[idx], 255).astype(np.uint8)


def _fp_chunk(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fingerprints of a chunk of SMILES as one CSR part: (indices, counts, row lengths), for the training
    tables' fingerprint stores (`casmi.inverse.data.build_fp_store`); the shared store's are `fp_cache`'s."""
    parts = [fingerprint(x) for x in smiles]
    return (np.concatenate([i for i, _ in parts]), np.concatenate([v for _, v in parts]),
            np.array([len(i) for i, _ in parts], np.int64))


class FpCache(FingerprintCache):
    """The shared fingerprint store: its records are made by `casmi.structure.featurise` (`rows` is its `ensure`)."""

    def __init__(self, root):
        super().__init__(root, None)

    def rows(self, smiles, workers: int = 20, chunk: int | None = None, commit_rows: int = 1 << 20) -> np.ndarray:
        """Store row of every entry of `smiles`, appending the fingerprints it lacks."""
        from casmi.structure import featurise

        return featurise.store_rows(self, "fp", smiles, workers, chunk, commit_rows)


def fp_cache() -> FpCache:
    """Candidate fingerprints, cached across runs; the name pins the fingerprint definition (count
    Morgan, atom-pair and topological-torsion generators and their sizes)."""
    return FpCache(CACHE / f"fp_morgan{FP_MORGAN_RADIUS}-{FP_MORGAN}_ap{FP_PAIR}_tt{FP_TORSION}")
