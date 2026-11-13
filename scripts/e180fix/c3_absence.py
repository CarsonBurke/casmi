"""Why C3 truths are absent from W1's guided candidate pool (data/eval_v2g/pool.parquet), by pool.

Each C3 truth's reachability from the structure database comes from `casmi.studies.c3_reach` (data/tmp/c3_reach.parquet,
computed on the NP-seeded eval_v2 pool's missed truths: verified one-step predecessors in COCONUT/LOTUS or PubChem-only,
two-step only, or none). Crossed with presence in the guided pool, that separates "no route under the edit grammar"
from "a route exists but neither the NP-seeded generator nor the spectrum-guided PubChem pass took it". c3_reach lists
only truths with some predecessor, so a missed truth without any is absent from it: the "not in c3_reach" bucket mixes
truths v2 found with truths no edit reaches, and its absent count is the latter.
"""
from pathlib import Path

import polars as pl

M = Path(__file__).resolve().parents[2]
q = pl.read_parquet(M / "data/tmp/heldout_rehearsal_20261108/strata/per_query.parquet", columns=["qid", "pool", "cls", "key"])
q = q.with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("cls") == "C3")
present = (pl.scan_parquet(M / "data/eval_v2g/pool.parquet").filter(pl.col("is_true"))
           .select(pl.col("qid").cast(pl.Int64), "guided", "generated").collect()
           .group_by("qid").agg(pl.col("guided").any(), pl.col("generated").any()))
r = pl.read_parquet(M / "data/tmp/c3_reach.parquet")
same = r.select("qid", "truth_key").unique().join(q.select("qid", "key"), on="qid")
print("c3_reach qids matching the eval truth key:", (same["truth_key"] == same["key"]).mean(), "of", same.height)
one = r.filter((pl.col("steps") == 1) & pl.col("verified"))
route = (q.select("qid")
         .join(one.group_by("qid").agg(pl.col("np").any().alias("np1"), pl.col("pub").any().alias("pub1")), on="qid", how="left")
         .join(r.filter(pl.col("steps") == 2).select("qid").unique().with_columns(two=pl.lit(True)), on="qid", how="left")
         .join(r.select("qid").unique().with_columns(missed_v2=pl.lit(True)), on="qid", how="left")
         .with_columns(route=pl.when(pl.col("missed_v2").is_null()).then(pl.lit("not in c3_reach: found by v2, or no predecessor"))
                       .when(pl.col("np1").fill_null(False)).then(pl.lit("1-step NP seed"))
                       .when(pl.col("pub1").fill_null(False)).then(pl.lit("1-step PubChem-only seed"))
                       .when(pl.col("two").fill_null(False)).then(pl.lit("2-step only"))
                       .otherwise(pl.lit("no route within 2 edits"))))
t = q.join(route.select("qid", "route"), on="qid").join(present, on="qid", how="left").with_columns(
    in_pool=pl.col("guided").is_not_null())
pl.Config.set_tbl_rows(40).set_tbl_width_chars(200)
print(t.group_by("pool", "route").agg(pl.len().alias("truths"), pl.col("in_pool").sum().alias("in v2g pool"),
                                       (~pl.col("in_pool")).sum().alias("absent")).sort("pool", "route"))
print(t.group_by("pool").agg(pl.len(), (~pl.col("in_pool")).mean().alias("absent share")).sort("pool"))
