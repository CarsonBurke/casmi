"""Can a query's own candidates pick out the database seed of its missing C3 truth?

`casmi.studies.c3_reach` finds, for each missed C3 truth, the database structures one edit away that
regenerate it; nearly all are PubChem-only, which the generator does not seed from. Seeding from every
PubChem structure in each edit's mass window is a haystack (thousands of seeds a window, each with
several products). Here the window's structures are ranked by their Morgan Tanimoto to the query's top
stage-1 candidates (its best guesses, which resemble the truth: median nearest same-formula candidate
0.68), and we report where the true seeds land, per edit, against the window's size. A seed rank of
r means generating from the top r seeds of that edit's window recovers the truth.

    CUDA_VISIBLE_DEVICES= python -m casmi.studies.c3_seed_rank --reach data/tmp/c3_reach.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from casmi.chem import morgan_fingerprints, tanimoto
from casmi.eval.candidates import BUCKET, eval_masses, window_buckets
from casmi.generate.edits import EDITS
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[4]
DB = ROOT / "data/db/structures.parquet"
TOPS = (1, 5, 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", type=Path, required=True, help="`casmi.studies.c3_reach --out`")
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "data/eval_v2")
    ap.add_argument("--ranked", type=Path, default=ROOT / "data/eval_v2/ranked_v3_frag_hn_nosid.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    queries = read_queries(args.queries)
    reach = pl.read_parquet(args.reach).filter((pl.col("steps") == 1) & pl.col("verified"))
    reach = reach.join(queries.select(pl.col("qid").cast(pl.Int64), "pool"), on="qid").filter(pl.col("pool").is_in(["np", "pub"]))
    pairs = reach.select("qid", "edit", pl.col("ik14").alias("seed_ik14")).unique()
    print(f"{pairs['qid'].n_unique()} reachable truths, {pairs.height} (truth, edit, seed) rows", flush=True)

    meta = pl.read_parquet(ROOT / "data/corpus/spectra_store/meta.parquet", columns=["adduct", "precursor_mz"])
    masses = eval_masses(queries, meta).select(pl.col("qid").cast(pl.Int64), "query_mass")
    edit_mass = pl.DataFrame({"edit": np.arange(len(EDITS), dtype=np.int64), "edit_mass": [float(e.mass) for e in EDITS]})
    edits = pairs.select("qid", "edit").unique().join(masses, on="qid").join(edit_mass, on="edit")
    windows = edits.with_columns(target=pl.col("query_mass") - pl.col("edit_mass")).with_columns(
        lo=pl.col("target") * (1 - args.ppm * 1e-6), hi=pl.col("target") * (1 + args.ppm * 1e-6))
    con = duckdb.connect()
    con.register("w", window_buckets(windows.select("qid", "edit", "lo", "hi")).to_arrow())
    seeds = con.execute(f"""
        SELECT w.qid, w.edit, d.ik14, first(d.smiles) AS smiles
        FROM read_parquet('{DB}') d JOIN w ON CAST(floor(d.mono * {BUCKET}) AS BIGINT) = w.bucket
        WHERE d.mono BETWEEN w.lo AND w.hi GROUP BY w.qid, w.edit, d.ik14""").pl()
    size = seeds.group_by("qid", "edit").len()
    print(f"window seeds: {seeds.height}; per (truth, edit) median {size['len'].median()}, "
          f"90th percentile {size['len'].quantile(0.9)}", flush=True)

    # The query's top stage-1 candidates (the truth is absent from these pools).
    ranked = pl.read_parquet(args.ranked).with_columns(pl.col("qid").cast(pl.Int64)).filter(
        pl.col("qid").is_in(pairs["qid"].unique().implode()))
    top = (ranked.sort("rank_score", descending=True).group_by("qid", maintain_order=True).head(max(TOPS))
           .with_columns(r=pl.int_range(pl.len()).over("qid")))
    pool_smiles = pl.scan_parquet(args.eval_dir / "pool.parquet").select(pl.col("qid").cast(pl.Int64), "ik14", "smiles")
    top = top.join(pool_smiles.collect(), on=["qid", "ik14"])
    seed_fp = morgan_fingerprints(seeds["smiles"].to_list(), args.workers)
    top_fp = morgan_fingerprints(top["smiles"].to_list(), args.workers)

    rows = []
    s_qid, s_edit = seeds["qid"].to_numpy(), seeds["edit"].to_numpy()
    t_qid, t_r = top["qid"].to_numpy(), top["r"].to_numpy()
    s_key = seeds["ik14"].to_numpy()
    for (q, e), true in pairs.group_by(["qid", "edit"]):
        sel = np.flatnonzero((s_qid == q) & (s_edit == e))
        is_true = np.isin(s_key[sel], true["seed_ik14"].to_numpy())
        if not is_true.any():
            continue
        row = {"qid": q, "edit": EDITS[e].name, "window": len(sel)}
        for k in TOPS:
            ref = np.flatnonzero((t_qid == q) & (t_r < k))
            sim = tanimoto(seed_fp[sel], top_fp[ref]).max(1)
            # The best-placed true seed; ties counted against.
            row[f"rank_top{k}"] = int((sim >= sim[is_true].max()).sum())
        rows.append(row)
    res = pl.DataFrame(rows)
    best = res.group_by("qid").agg(pl.col(f"rank_top{k}").min() for k in TOPS)
    with pl.Config(tbl_rows=-1, tbl_width_chars=200):
        print(res.group_by("edit").agg(pl.len().alias("n"), pl.col("window").median().alias("window_med"),
                                       *(pl.col(f"rank_top{k}").median().alias(f"med_rank_top{k}") for k in TOPS))
              .sort("n", descending=True))
        cut = [1, 5, 10, 20, 50, 100, 1000]
        print("share of reachable truths whose best true seed ranks within r (any edit):")
        print(pl.DataFrame({"r": cut, **{f"top{k}": [float((best[f'rank_top{k}'] <= c).mean()) for c in cut] for k in TOPS}}))


if __name__ == "__main__":
    main()
