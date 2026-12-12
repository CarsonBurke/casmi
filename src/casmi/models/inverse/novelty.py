from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.core.chem import morgan_fingerprints

ROOT = Path(__file__).resolve().parents[4]
BIN_EDGES = (0.4, 0.6, 0.8)


def novelty_bin(maxsim: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(BIN_EDGES), maxsim, side="left")


@njit(parallel=True, cache=True)
def max_tanimoto(query: np.ndarray, ref: np.ndarray, query_group: np.ndarray, ref_group: np.ndarray) -> np.ndarray:
    n, m, w = query.shape[0], ref.shape[0], query.shape[1]
    ref_count = np.zeros(m, np.int64)
    for j in range(m):
        for k in range(w):
            ref_count[j] += _popcount(ref[j, k])
    out = np.zeros(n)
    for i in prange(n):
        qc = 0
        for k in range(w):
            qc += _popcount(query[i, k])
        best = 0.0
        for j in range(m):
            if ref_group[j] == query_group[i]:
                continue
            inter = 0
            for k in range(w):
                inter += _popcount(query[i, k] & ref[j, k])
            union = qc + ref_count[j] - inter
            if union > 0:
                s = inter / union
                if s > best:
                    best = s
        out[i] = best
    return out


@njit(inline="always")
def _popcount(x: np.uint64) -> int:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


def training_proximity(structures: pl.DataFrame, held_out: np.ndarray, workers: int) -> np.ndarray:
    fps = morgan_fingerprints(structures["smiles"].to_list(), workers)
    group = structures["key"].fill_null("").cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    train = ~np.isin(structures["mol_id"].to_numpy(), held_out)
    return max_tanimoto(fps, np.ascontiguousarray(fps[train]), group, group[train])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "key", "smiles"])
    maxsim = training_proximity(structures, np.load(args.splits / "train_excluded_mols.npy"), args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    structures.select("mol_id").with_columns(pl.Series("maxsim_train", maxsim, pl.Float32)).write_parquet(args.out)


if __name__ == "__main__":
    main()
