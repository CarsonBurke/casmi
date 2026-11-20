"""Per list row, the Morgan r2/2048 Tanimoto of the candidate to its query's truth (CPU, after prepare.py).

    python scripts/toys/discriminate/tanimoto.py

Store rows read `isomers/fp.npy`; a truth outside the store is fingerprinted once (`casmi.chem.morgan_fingerprints`).
Bands follow toy-observe: far < .3, .3-.5, mid .5-.7, near .7-.85, >= .85. Writes `tan` into lists.parquet.
"""

from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/toys_20261119/discriminate"


def main() -> None:
    from casmi.chem import morgan_fingerprints

    lists = pl.read_parquet(OUT / "lists.parquet").drop("tan", strict=False)
    cands = pl.read_parquet(OUT / "cands.parquet", columns=["row", "smiles"])
    fp = np.load(ROOT / "data/e2s/isomers/fp.npy", mmap_mode="r")
    rows = cands["row"].to_numpy()
    out = np.zeros((len(rows), fp.shape[1]), np.uint64)
    have = rows >= 0
    order = np.argsort(rows[have])
    out[np.flatnonzero(have)[order]] = fp[rows[have][order]]
    if (~have).any():
        out[~have] = morgan_fingerprints(cands.filter(~pl.Series(have))["smiles"].to_list())
    cand = lists["cand"].to_numpy()
    qid = lists["qid"].to_numpy()
    truth = lists.filter("is_true").group_by("qid").agg(pl.col("cand").first())
    tq = np.full(qid.max() + 1, -1, np.int64)
    tq[truth["qid"].to_numpy()] = truth["cand"].to_numpy()
    a, b = out[cand], out[tq[qid]]
    inter = np.bitwise_count(a & b).sum(1)
    union = np.bitwise_count(a | b).sum(1)
    tan = (inter / np.maximum(union, 1)).astype(np.float32)
    lists.with_columns(tan=pl.Series(tan)).write_parquet(OUT / "lists.parquet")
    print(lists.with_columns(tan=pl.Series(tan)).filter(~pl.col("is_true")).select(
        pl.col("tan").cut([0.3, 0.5, 0.7, 0.85]).value_counts()).unnest("tan"))


if __name__ == "__main__":
    main()
