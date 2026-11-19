"""Spectral ceiling + a structure prior that orders only the confusable rivals: a rival counts above the truth with
its ceiling confusion probability only if the prior also ranks it above (literature count; ties half)."""

import polars as pl
from npex import pb_rr

D = "data/tmp/toys_20261119/observe/"
riv = pl.read_parquet(D + "npex_rival_p.parquet").join(
    pl.read_parquet(D + "npex_rivals.parquet", columns=["qid", "ik14", "pc_literature"]), on=["qid", "ik14"]
)
w = pl.read_parquet(D + "npex_windows.parquet", columns=["qid", "is_true", "pc_literature"])
tl = w.filter("is_true").group_by("qid").agg(tlit=pl.col("pc_literature").fill_null(0).max())
r = riv.join(tl, on="qid").with_columns(lit=pl.col("pc_literature").fill_null(0))
r = r.with_columns(
    pw=pl.when(pl.col("lit") > pl.col("tlit"))
    .then(pl.col("p"))
    .when(pl.col("lit") == pl.col("tlit"))
    .then(0.5 * pl.col("p"))
    .otherwise(0.0)
)
q = r.group_by("qid").agg(pl.col("pw"), pl.col("p"), tlit=pl.col("tlit").first())
q = q.with_columns(
    rr_prior=pl.Series([pb_rr(x)[0] for x in q["pw"].to_list()]),
    rr=pl.Series([pb_rr(x)[0] for x in q["p"].to_list()]),
)
print(
    "spectral ceiling",
    round(q["rr"].mean(), 4),
    "| + literature prior among confusable",
    round(q["rr_prior"].mean(), 4),
)
print(
    q.group_by(pop=pl.col("tlit").cut([0.5, 10, 100], labels=["0", "1-10", "10-100", ">100"]))
    .agg(pl.len(), pl.col("rr").mean().round(3), pl.col("rr_prior").mean().round(3))
    .sort("pop")
)
