"""Near-mass decoys of other formulas: database structures that a test query of each corpus structure
would retrieve alongside it, for training the inverse model to compare candidates across formulas.

A test query's candidates are every database structure within the retrieval window of its mass
(`casmi.eval.candidates.build_candidates`, 10 ppm), a median of ~31 formulas. Same-formula decoys
(`casmi.data.decoys`) only teach ranking within one formula; these teach the rest. For each corpus
structure, up to `--per-mol` database structures within `--ppm` of its mass with another formula, drawn
uniformly from the window (as retrieval would return them), deterministically.

Each structure carries its metric key (`casmi.eval.candidates.metric_keys`; structures without one are
left out), so training can exclude held-out structures exactly: the database writes SMILES differently
from the corpus, so SMILES equality misses them.

Output: data/decoys/foreign.parquet sorted by mol_id (mol_id, formula, key, smiles), data/decoys/foreign_fp/
(inverse-model fingerprints, same row order) and their graphs in the graph cache.

    uv run python -m casmi.data.foreign
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.candidates import metric_keys
from casmi.inverse.data import build_fp_store
from casmi.molgraph import graph_cache

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/decoys"


def sample_windows(mono: np.ndarray, formula: np.ndarray, mass: np.ndarray, own: np.ndarray, ppm: float, k: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(query index, row) pairs: for each query mass `mass[i]`, up to `k` distinct rows of the ascending
    `mono` within `ppm` whose `formula` code differs from `own[i]`, uniformly at random."""
    lo = np.searchsorted(mono, mass * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(mono, mass * (1 + ppm * 1e-6), side="right")
    qs, rows = [], []
    for i in range(len(mass)):
        n = hi[i] - lo[i]
        if n == 0:
            continue
        # Oversample, then drop same-formula rows: most windows are dominated by other formulas.
        pick = lo[i] + rng.choice(n, min(n, 4 * k), replace=False)
        pick = pick[formula[pick] != own[i]][:k]
        if len(pick) < k and n > 4 * k:  # a window crowded by the query's own formula: scan it all
            every = np.arange(lo[i], hi[i])
            every = every[formula[every] != own[i]]
            pick = rng.choice(every, min(k, len(every)), replace=False)
        qs.append(np.full(len(pick), i))
        rows.append(pick)
    return np.concatenate(qs), np.concatenate(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-mol", type=int, default=16)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    db_path = ROOT / "data/db/structures.parquet"
    db = pl.scan_parquet(db_path).select("mono", "formula").with_row_index("row").collect()
    db = db.with_columns(pl.col("formula").cast(pl.Categorical)).sort("mono")
    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "formula", "mass"])
    # Corpus formulas as the database's codes (a formula absent from the database differs from all of them).
    codes = dict(zip(db["formula"].cat.get_categories().to_list(), range(db["formula"].cat.get_categories().len()),
                     strict=True))
    own = np.array([codes.get(f, -1) for f in corpus["formula"].to_list()])
    i, pick = sample_windows(db["mono"].to_numpy(), db["formula"].to_physical().to_numpy().astype(np.int64),
                             corpus["mass"].to_numpy(), own, args.ppm, args.per_mol, np.random.default_rng(0))
    chosen = pl.DataFrame({"mol_id": corpus["mol_id"].to_numpy()[i], "row": db["row"].to_numpy()[pick]})
    del db
    smiles = (pl.scan_parquet(db_path).select("formula", "smiles").with_row_index("row")
              .join(chosen.lazy().select("row").unique(), on="row").collect())
    keys = metric_keys(smiles["smiles"].unique().to_list(), args.workers)
    out = (chosen.join(smiles, on="row").join(keys, on="smiles", how="left").filter(pl.col("key").is_not_null())
           .sort("mol_id", "row").select("mol_id", "formula", "key", "smiles"))
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT / "foreign.parquet")
    build_fp_store(out["smiles"].to_list(), OUT / "foreign_fp", args.workers)
    graph_cache().rows(out["smiles"], workers=args.workers)
    per = out.group_by("mol_id").len()["len"]
    print(f"foreign rows {out.height} for {per.len()} of {corpus.height} structures; per structure median "
          f"{per.median()} p10 {per.quantile(0.1)}")


if __name__ == "__main__":
    main()
