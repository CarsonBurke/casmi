"""Library coverage of a structure's chemical neighbourhood: Morgan Tanimoto to its nearest training-library
structure other than itself (by metric key).

Analog evidence (`casmi.analogs`), and the inverse model's knowledge of a compound family, are only as good
as the library's coverage of the truth's neighbourhood. Eval C2/C3 truths are structures that have public
spectra (withheld for the eval), and such structures come in deposited series whose other members stay in
the library: median coverage 0.80 (`np`) and 0.74 (`pub`). A test C2 structure has no public spectra by
definition; COCONUT/LOTUS structures without spectra have median coverage 0.52 (`casmi.studies.c2_reference`).
`casmi.eval.report` reweights eval queries by it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.chem import morgan_fingerprints

ROOT = Path(__file__).resolve().parents[4]


@njit(inline="always")
def _popcount(x: np.uint64) -> int:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(parallel=True, cache=True)
def _nearest(q: np.ndarray, lib: np.ndarray, q_key: np.ndarray, lib_key: np.ndarray) -> np.ndarray:
    """Per query row, the best Tanimoto to a library row with a different key."""
    lib_bits = np.zeros(len(lib), np.int64)
    for j in prange(len(lib)):
        for w in range(lib.shape[1]):
            lib_bits[j] += _popcount(lib[j, w])
    out = np.zeros(len(q))
    for i in prange(len(q)):
        q_bits = 0
        for w in range(q.shape[1]):
            q_bits += _popcount(q[i, w])
        best = 0.0
        for j in range(len(lib)):
            if lib_key[j] == q_key[i]:
                continue
            inter = 0
            for w in range(q.shape[1]):
                inter += _popcount(q[i, w] & lib[j, w])
            union = q_bits + lib_bits[j] - inter
            if union > 0 and inter / union > best:
                best = inter / union
        out[i] = best
    return out


def library_coverage(smiles: list[str], keys: list[str | None], workers: int = 16) -> np.ndarray:
    """Tanimoto of each structure to its nearest training-library structure with a different metric key
    (`keys`; None for structures that cannot be in the library, which then compare against all)."""
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"])
    codes = {k: i for i, k in enumerate(structures["key"].unique().sort().to_list())}
    lib_key = structures["key"].replace_strict(codes, return_dtype=pl.Int64).to_numpy()
    q_key = np.array([codes.get(k, -1) if k is not None else -1 for k in keys], np.int64)
    lib_fp = morgan_fingerprints(structures["smiles"].to_list(), workers)
    return _nearest(morgan_fingerprints(smiles, workers), lib_fp, q_key, lib_key)
