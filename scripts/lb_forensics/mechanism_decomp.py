"""Exact split of each query's RR change between two systems by the kind of rival that moved past the truth.

RR = 1 / (1 + n_above) (ties counted 1/2). RR_B - RR_A = -(n_B - n_A) / ((1 + n_A)(1 + n_B)) and n_B - n_A is a sum
over rival kinds, so the change splits exactly by kind. Queries whose truth is below rank 25 in both systems
contribute 0 (MRR@25). Rival kinds: np (COCONUT/LOTUS), pc (PubChem-only), gen_guided / gen_edit (in no DB).
Mean contribution per query, x 1000, per pool x class.
"""
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parents[2] / "data/tmp/lb_forensics_20261109"
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250)
f = pl.read_parquet(OUT / "mech_flips.parquet").with_columns(
    rk=pl.when(pl.col("kind") == "gen").then(pl.when(pl.col("guided")).then(pl.lit("gen_guided")).otherwise(pl.lit("gen_edit")))
    .otherwise(pl.col("kind")),
    env_hi=pl.col("env_ratio") > 0)
q = pl.read_parquet(OUT / "rr.parquet", columns=["qid", "pool", "cls"])
SYS = ("W1", "W1E", "A3")
n = f.group_by("qid").agg(*[(pl.col(f"ab_{s}").cast(pl.Float64) + .5 * pl.col(f"tie_{s}").cast(pl.Float64)).sum().alias(f"n_{s}") for s in SYS])
by = (f.group_by("qid", "rk").agg(*[(pl.col(f"ab_{s}").cast(pl.Float64) + .5 * pl.col(f"tie_{s}").cast(pl.Float64)).sum().alias(f"k_{s}") for s in SYS]))
d = q.join(n, on="qid", how="left").with_columns(pl.col(f"n_{s}").fill_null(0.0) for s in SYS)
for a, b in (("W1", "W1E"), ("W1E", "A3"), ("W1", "A3")):
    live = (pl.col(f"n_{a}") < 25) | (pl.col(f"n_{b}") < 25)
    fac = pl.when(live).then(-1.0 / ((1 + pl.col(f"n_{a}")) * (1 + pl.col(f"n_{b}")))).otherwise(0.0)
    x = (by.join(d.select("qid", "pool", "cls", fac.alias("fac")), on="qid")
         .with_columns(c=(pl.col(f"k_{b}") - pl.col(f"k_{a}")) * pl.col("fac") * 1000))
    tot = d.group_by("pool", "cls").agg(nq=pl.len())
    t = (x.group_by("pool", "cls", "rk").agg(pl.col("c").sum()).join(tot, on=["pool", "cls"])
         .with_columns((pl.col("c") / pl.col("nq")).round(1).alias("per_q"))
         .pivot(on="rk", index=["pool", "cls", "nq"], values="per_q").sort("pool", "cls").fill_null(0.0))
    print(f"\n=== {a} -> {b}: RR change x1000 per query, split by kind of rival that moved")
    print(t.with_columns(total=pl.sum_horizontal(pl.exclude("pool", "cls", "nq")).round(1)))
    # RR-weighted env profile of rivals that moved past the truth
    xe = (f.join(d.select("qid", "pool", fac.alias("fac")), on="qid")
          .with_columns(c=((pl.col(f"ab_{b}").cast(pl.Float64) + .5 * pl.col(f"tie_{b}").cast(pl.Float64))
                           - (pl.col(f"ab_{a}").cast(pl.Float64) + .5 * pl.col(f"tie_{a}").cast(pl.Float64))) * pl.col("fac") * 1000)
          .group_by("pool", "env_hi").agg(pl.col("c").sum()).join(d.group_by("pool").agg(nq=pl.len()), on="pool")
          .with_columns((pl.col("c") / pl.col("nq")).round(1).alias("per_q")).sort("pool", "env_hi"))
    print("  by rival env_ratio > 0 (NP-like):"); print(xe.select("pool", "env_hi", "per_q"))
