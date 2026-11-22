"""Reach ceiling in the series-absent regime: the writer's standing hold-out (`data/aligned/holdouts/novel_z.parquet`).

A "z" structure has no database or training structure carrying one of its half-cores; its "z_mate"s share one with
it and are held too, so no series member trains. Writer A (`runs/aligned/ab/novel-z`, step 15000) trained under the
hold-out (its reach report records the digest), and its 512 draws at the truth formula are archived
(`holdout_reach/rows.parquet`). On clean z it writes the truth for .18 of queries (.099 standardised to the mates'
cells, docs/history/denovo-decision-2026-11-19.md).

Sources, read by `casmi.absent.reach`:
- `az`: A's distinct draws by score (edited up to rank 10);
- `lib`: library spectral analogues (top 8, eval analogue index) with every held structure and twin withheld from the
  index, i.e. what a series-absent query can retrieve.

    python -m casmi.absent.novel --out data/tmp/writer_20261120/reach_novel --workers 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.absent.reach import SEEDS_SCHEMA, Truths, ik14s, reach
from casmi.analogs import AnalogIndex, search_analogs
from casmi.data.library import reference_store, reference_structures

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RUNS = DATA.resolve().parent / "runs"
HOLDOUT = DATA / "aligned/holdouts/novel_z.parquet"
A_REACH = RUNS / "aligned/ab/novel-z/holdout_reach/rows.parquet"
A_READ = DATA / "tmp/aligned_20261116/agents/novel-read/read_rows.parquet"
INDEX = DATA / "eval/analog_index"
EDIT_K = {"az": 10, "lib": 8}
K = 8


def truths(workers: int) -> tuple[Truths, pl.DataFrame]:
    a = pl.read_parquet(A_REACH, columns=["qid", "pool", "mol_id", "smiles"])
    read = (pl.read_parquet(A_READ, columns=["qid", "run", "step", "clean", "lib", "np_like", "nn_train"])
            .filter((pl.col("run") == "novel-z") & (pl.col("step") == 15000)).drop("run", "step"))
    lib = reference_structures(["mol_id", "key", "smiles"]).cast({"mol_id": pl.Int64})
    t = (a.select("qid", "pool", "mol_id").join(lib, on="mol_id", how="left").join(read, on="qid", how="left"))
    if t["smiles"].null_count() or t["clean"].null_count():
        raise ValueError("a hold-out query lacks its structure or its archived read")
    t = t.join(ik14s(t["smiles"].to_list(), workers), on="smiles", how="left")
    seeds = (a.select("qid", "smiles").explode("smiles").drop_nulls("smiles")
             .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
             .select("qid", source=pl.lit("az"), rank="rank", smiles="smiles"))
    return Truths(t.with_columns(pl.col("qid").cast(pl.UInt32), nn_band=pl.col("pool"))), seeds


def analogues(t: Truths, workers: int) -> pl.DataFrame:
    store = reference_store()
    index = AnalogIndex.published(INDEX)
    held = pl.read_parquet(HOLDOUT, columns=["key", "kind"]).filter(pl.col("kind").is_in(["structure", "twin"]))
    lib = reference_structures(["mol_id", "key"]).cast({"mol_id": pl.Int64})
    held_mols = lib.join(held, on="key")["mol_id"].to_numpy()
    meta = store.meta.select(pl.col("mol_id").cast(pl.Int64)).with_row_index("row")
    held_rows = meta.filter(pl.col("mol_id").is_in(held_mols))["row"].to_numpy().astype(np.int64)
    own = (meta.join(t.frame.select("qid", "mol_id"), on="mol_id")
           .group_by("qid").agg(spectra=pl.col("row").cast(pl.Int64)))
    if own.height != t.frame.height:
        raise ValueError("a hold-out structure has no library spectrum to query with")
    hits = search_analogs(own, store, index, workers, k_analogs=K, exclude_index_rows=held_rows)
    if hits["mol_id"].is_in(held_mols).any():
        raise ValueError("a held structure was retrieved")
    smiles = reference_structures(["mol_id", "smiles"]).cast({"mol_id": pl.Int64})
    return (hits.join(smiles, on="mol_id").sort("qid", "sim", descending=[False, True])
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))
            .select("qid", source=pl.lit("lib"), rank="rank", smiles="smiles"))


def summarize(r: pl.DataFrame, t: Truths) -> dict:
    out = {}
    q = t.frame.select("qid", "pool", "clean")
    for src in r["source"].unique().sort():
        part = q.join(r.filter(pl.col("source") == src), on="qid", how="left")
        cols = {}
        for k in (1, 10, 512):
            cols[f"direct@{k}"] = (pl.col("direct") <= k).fill_null(False)
        for k in (1, 8, 10):
            cols[f"edit1@{k}"] = ((pl.col("edit1") <= k) & ~pl.col("derivative").fill_null(False)).fill_null(False)
            cols[f"edit2@{k}"] = (pl.col("edit2") <= k).fill_null(False)
        cols["within2"] = cols["direct@512"] | cols["edit1@10"] | cols["edit2@10"]
        g = part.with_columns(**cols).group_by("pool", "clean").agg(pl.len().alias("n"), *[pl.col(c).mean() for c in cols])
        out[src] = g.sort("pool", "clean").to_dicts()
    wide = q
    for src in r["source"].unique().sort():
        p = r.filter(pl.col("source") == src)
        wide = wide.join(p.select("qid", **{f"{src}_any": (pl.col("direct") <= 512).fill_null(False)
                                             | ((pl.col("edit1") <= EDIT_K[src]) & ~pl.col("derivative").fill_null(False)).fill_null(False)
                                             | (pl.col("edit2") <= EDIT_K[src]).fill_null(False),
                                             f"{src}_direct": (pl.col("direct") <= 512).fill_null(False)}),
                         on="qid", how="left")
    wide = wide.with_columns(pl.exclude("qid", "pool", "clean").fill_null(False))
    union = {"az direct": pl.col("az_direct"), "az within 2": pl.col("az_any"),
             "az within 2 | lib within 2": pl.col("az_any") | pl.col("lib_any")}
    out["unions"] = (wide.with_columns(**union).group_by("pool", "clean")
                     .agg(pl.len().alias("n"), *[pl.col(c).mean() for c in union]).sort("pool", "clean").to_dicts())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        t, az = truths(args.workers)
        path = args.out / "seeds_lib.parquet"  # the slow step: persisted, reused on a rerun
        if not path.exists():
            analogues(t, args.workers).cast(SEEDS_SCHEMA).write_parquet(path)
        lib = pl.read_parquet(path)
        seeds = pl.concat([az.cast(SEEDS_SCHEMA), lib.cast(SEEDS_SCHEMA)]).unique(
            ["qid", "source", "smiles"], keep="first", maintain_order=True)
        seeds.write_parquet(args.out / "seeds.parquet")
        t.frame.write_parquet(args.out / "truths.parquet")
        r = reach(seeds, t, EDIT_K, args.workers)
        r.write_parquet(args.out / "reach.parquet")
    summary = summarize(r, t)
    summary["scope"] = scope.report()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
