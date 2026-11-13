"""Headroom screen for the RAG reference-coverage feature (casmi.forward.rag_relations) as a Stage-2 input.

On the relations diagnostic's (truth, same-formula rival) pairs (data/tmp/ragfwd_20261108/eval/report_relations.parquet:
per query the truth and 4 rivals, 2 of them W1's strongest), how often does each coverage measure put the truth
above the rival, overall and split by whether W1's Stage 2 (data/eval_v2g/ranked_v3frag_g_s2.parquet) already does?
A feature can only add rank where W1 is wrong; agreement there near .5 means no usable headroom beyond W1's features.
Candidates are compared by metric key (the metric's identity), each key at its best W1 score in the query.
"""
from pathlib import Path

import polars as pl

M = Path(__file__).resolve().parents[2]
R = M / "data/tmp/ragfwd_20261108/eval"
rel = pl.read_parquet(R / "report_relations.parquet").with_columns(
    cov_reach=pl.col("cov_same") + pl.col("cov_shifted"), cov_reach_local=pl.col("cov_same") + pl.col("cov_shifted") + pl.col("cov_local"))
keys = pl.read_parquet(R / "report_candidates.parquet", columns=["qid", "ik14", "metric_key"])
w1 = (pl.scan_parquet(M / "data/eval_v2g/ranked_v3frag_g_s2.parquet").select("qid", "ik14", "rank_score")
      .join(keys.lazy(), on=["qid", "ik14"]).group_by("qid", "metric_key").agg(pl.col("rank_score").max().alias("w1"))
      .collect())
q = pl.read_parquet(R / "report_queries.parquet", columns=["qid", "pool", "cls"])
covs = ["cov_same", "cov_shifted", "cov_local", "cov_matched", "cov_reach", "cov_reach_local"]
t = rel.join(w1, on=["qid", "metric_key"], how="left")
print("rows without a W1 score:", t["w1"].null_count(), "of", t.height)
truth = t.filter(pl.col("is_truth")).select("qid", *[pl.col(c).alias(f"{c}_t") for c in [*covs, "w1"]])
pairs = t.filter(~pl.col("is_truth")).join(truth, on="qid").join(q, on="qid").with_columns(
    w1_right=pl.col("w1_t") > pl.col("w1"),
    grp=pl.when(pl.col("pool") == "e180").then(pl.lit("e180")).otherwise(pl.lit("np/pub")) + " " + pl.col("cls"))
# win = 1, tie = .5, loss = 0 (expected order under a random tie break)
wins = [(pl.when(pl.col(f"{c}_t") > pl.col(c)).then(1.0).when(pl.col(f"{c}_t") == pl.col(c)).then(0.5).otherwise(0.0)).alias(c)
        for c in covs]
pairs = pairs.with_columns(wins)
pl.Config.set_tbl_rows(40).set_tbl_cols(20).set_tbl_width_chars(250).set_float_precision(3)
for by in (["grp"], ["grp", "w1_right"]):
    print(pairs.group_by(by).agg(pl.len().alias("pairs"), pl.col("w1_right").mean().alias("w1_acc"), *[pl.col(c).mean() for c in covs])
          .sort(by), flush=True)
