"""How near each query's truth is to what the writer trains on: its nearest neighbour by Morgan Tanimoto.

    python -m casmi.aligned.novelty [--out data/aligned/novelty.parquet] [--threads 8]

For every S1 and evaluation query of the pack: `prior_nn`, the largest Tanimoto (Morgan r2, 2048 bits,
`casmi.chem.morgan_fingerprints`) between its truth and a usable prior structure (`data/denovo/corpus`, its
`excluded` rows left out), and `train_nn`, the same against the training molecules (`molecules.parquet`'s `train`).
Reach is read by bands of max(prior_nn, train_nn): a truth with a near-identical training structure is regenerated,
not written (`docs/history/aligned-design-2026-11-16.md`, Reads).

The scan is exact. A row whose bit count rules out beating the query's best so far (min/max of the two counts bounds
Tanimoto) is skipped, so most of the 8.4M x queries pairs cost one comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from casmi import usage
from casmi.aligned.pack import OUT as PACK
from casmi.aligned.pack import PRIOR, STRUCTURES

OUT = PACK.parent / "novelty.parquet"


@njit(cache=True, inline="always")
def _bits(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, parallel=True)
def nearest(queries: np.ndarray, rows: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Per query fingerprint (packed uint64 words), the largest Tanimoto to a usable row."""
    W = queries.shape[1]
    row_bits = np.zeros(len(rows), np.int64)
    for r in prange(len(rows)):
        n = 0
        for w in range(W):
            n += _bits(rows[r, w])
        row_bits[r] = n
    best = np.zeros(len(queries))
    for q in prange(len(queries)):
        n_q = 0
        for w in range(W):
            n_q += _bits(queries[q, w])
        top = 0.0
        for r in range(len(rows)):
            n_r = row_bits[r]
            if not usable[r] or min(n_q, n_r) <= top * max(n_q, n_r):
                continue
            inter = 0
            for w in range(W):
                inter += _bits(queries[q, w] & rows[r, w])
            union = n_q + n_r - inter
            if union > 0 and inter > top * union:
                top = inter / union
        best[q] = top
    return best


def main() -> None:
    from casmi.chem import morgan_fingerprints

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    set_num_threads(min(args.threads, 8))
    start = time.monotonic()
    with usage.Scope() as scope:
        queries = pl.read_parquet(args.pack / "queries.parquet").select("set", "qid", "mol_id", "pool", "cls")
        molecules = pl.read_parquet(args.pack / "molecules.parquet", columns=["mol_id", "train"])
        structures = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).with_columns(pl.col("mol_id").cast(pl.Int64))
        truths = queries.join(structures, on="mol_id", how="left", maintain_order="left")
        fq = morgan_fingerprints(truths["smiles"].to_list())
        train = structures.join(molecules.filter("train").select(pl.col("mol_id").cast(pl.Int64)), on="mol_id")
        ft = morgan_fingerprints(train["smiles"].to_list(), workers=min(args.threads, 8))
        usable = ~pl.read_parquet(PRIOR / "corpus.parquet", columns=["excluded"])["excluded"].to_numpy()
        prior = np.load(PRIOR / "fps.npy", mmap_mode="r")
        out = truths.drop("smiles").with_columns(prior_nn=pl.Series(nearest(fq, prior, usable)),
                                                 train_nn=pl.Series(nearest(fq, ft, np.ones(len(ft), bool))))
        out.write_parquet(args.out)
    report = {"queries": len(out), "prior_rows": int(usable.sum()), "train_molecules": len(train),
              "seconds": time.monotonic() - start, "scope": scope.report()}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    with pl.Config(tbl_rows=20):
        print(out.group_by("set", "pool", "cls").agg(
            n=pl.len(), nn_median=pl.max_horizontal("prior_nn", "train_nn").median().round(3),
            share_ge_07=(pl.max_horizontal("prior_nn", "train_nn") >= 0.7).mean().round(3),
            share_lt_05=(pl.max_horizontal("prior_nn", "train_nn") < 0.5).mean().round(3)).sort("set", "pool", "cls"))


if __name__ == "__main__":
    main()
