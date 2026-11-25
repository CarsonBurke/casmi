"""Bit family layout and compact fingerprints for fit and candidate scoring."""

from __future__ import annotations

import numpy as np
from numba import njit
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from casmi.cache import CACHE, FingerprintCache
from casmi.chem import MORGAN_BITS
from casmi.inverse.fingerprint import FP_DIM, FP_MORGAN, FP_PAIR, FP_TORSION

R1 = 1024
MACCS = 168  # RDKit uses indices 0..166. Pad only the stored byte.
BITS = FP_DIM + MORGAN_BITS + R1 + MACCS
FAMILIES = (FP_MORGAN, FP_PAIR, FP_TORSION, MORGAN_BITS, R1, MACCS)


def extra_chunk(smiles: list[str]) -> tuple[np.ndarray, None, np.ndarray]:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=R1)
    indices = []
    for drawing in smiles:
        mol = Chem.MolFromSmiles(drawing)
        if mol is None:
            indices.append(np.zeros(0, dtype=np.uint16))
            continue
        indices.append(np.concatenate((np.asarray(generator.GetFingerprint(mol).GetOnBits(), dtype=np.uint16),
                                       R1 + np.asarray(MACCSkeys.GenMACCSKeys(mol).GetOnBits(), dtype=np.uint16))))
    return (np.concatenate(indices) if indices else np.zeros(0, dtype=np.uint16), None,
            np.array([len(row) for row in indices], dtype=np.int64))


def extra_cache() -> FingerprintCache:
    return FingerprintCache(CACHE / "spec2fp-morgan1-1024-maccs167", extra_chunk, val_dtype=None)


@njit(cache=True)
def add_csr(dest: np.ndarray, start: int, rows: np.ndarray, indices: np.ndarray, offsets: np.ndarray) -> None:
    """OR one family of CSR indices into little-endian packed bits."""
    for i, row in enumerate(rows):
        for j in range(offsets[row], offsets[row + 1]):
            bit = start + int(indices[j])
            dest[i, bit // 8] |= np.uint8(1 << (bit % 8))


def family_weights() -> np.ndarray:
    """Equal weight per family, excluding the storage padding."""
    weights = np.concatenate([np.full(n, BITS / n / len(FAMILIES), np.float32) for n in FAMILIES])
    weights[-MACCS:-1] *= MACCS / (MACCS - 1)
    weights[-1] = 0
    return weights
