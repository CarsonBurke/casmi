from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.eval.candidates import metric_keys
from casmi.core.molgraph import graph_cache
from casmi.models.inverse.data import build_fp_store

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/decoys"


def sample_windows(mono: np.ndarray, formula: np.ndarray, mass: np.ndarray, own: np.ndarray, ppm: float, k: int,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    lo = np.searchsorted(mono, mass * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(mono, mass * (1 + ppm * 1e-6), side="right")
    qs, rows = [], []
    for i in range(len(mass)):
        n = hi[i] - lo[i]
        if n == 0:
            continue
        pick = lo[i] + rng.choice(n, min(n, 4 * k), replace=False)
        pick = pick[formula[pick] != own[i]][:k]
        if len(pick) < k and n > 4 * k:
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
