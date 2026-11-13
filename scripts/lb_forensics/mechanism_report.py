"""Read mech_flips / mech_query (scripts/lb_forensics/mechanism.py): what kind of rival each change promotes over
the truth, per pool x class, and how the truth's own env scores and literature rank relate to the change.

Contrasts: B vs A for (W1 -> W1E: env prior), (W1E -> A3: mined8x + A3 stage 1 + refit), (W1 -> A3).
"promoted" = rivals above the truth in B, not in A; "demoted" = the reverse. Ties are ignored.
"""
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parents[2] / "data/tmp/lb_forensics_20261109"
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250)
f = pl.read_parquet(OUT / "mech_flips.parquet")
q = pl.read_parquet(OUT / "mech_query.parquet")
nq = q.group_by("pool", "cls").agg(nq=pl.len())
for a, b in (("W1", "W1E"), ("W1E", "A3"), ("W1", "A3")):
    t = f.with_columns(promo=pl.col(f"ab_{b}") & ~pl.col(f"ab_{a}") & ~pl.col(f"tie_{a}"),
                       demo=pl.col(f"ab_{a}") & ~pl.col(f"ab_{b}") & ~pl.col(f"tie_{b}"),
                       rk=pl.when(pl.col("guided") & (pl.col("kind") == "gen")).then(pl.lit("gen_guided"))
                       .when(pl.col("kind") == "gen").then(pl.lit("gen_edit")).otherwise(pl.col("kind")))
    s = (t.group_by("pool", "cls", "rk").agg(promo=pl.col("promo").sum(), demo=pl.col("demo").sum())
         .join(nq, on=["pool", "cls"]).with_columns(net_per_100q=((pl.col("promo") - pl.col("demo")) / pl.col("nq") * 100).round(1))
         .sort("pool", "cls", "rk"))
    print(f"\n=== {a} -> {b}: rivals newly above (promo) / newly below (demo) the truth, by rival kind")
    print(s)
    e = (t.filter(pl.col("promo") | pl.col("demo"))
         .group_by("pool", pl.when(pl.col("promo")).then(pl.lit("promo")).otherwise(pl.lit("demo")).alias("dir"))
         .agg(pl.len(), pl.col("env_seen").mean().round(3), pl.col("env_ratio").mean().round(3),
              pl.col("env_np_min").mean().round(2), pl.col("lit").median(), (pl.col("guided_routes").fill_null(0)).mean().round(2))
         .sort("pool", "dir"))
    print(e)
print("\n=== truth env / literature by pool x class (truth rows)")
print(q.group_by("pool", "cls").agg(pl.len(), pl.col("env_seen").mean().round(3), pl.col("env_ratio").mean().round(3),
                                    pl.col("env_np_min").mean().round(2), pl.col("lit_above").mean().round(3),
                                    pl.col("guided_routes").fill_null(0).mean().round(2)).sort("pool", "cls"))
print("\n=== rivals above the truth (any system) vs truth, env_seen, by pool")
print(f.group_by("pool").agg(pl.len(), pl.col("env_seen").mean().round(3), pl.col("env_ratio").mean().round(3)).sort("pool"))
