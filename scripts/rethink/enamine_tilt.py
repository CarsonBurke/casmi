"""Selection-prior check: W1 on e180 (and np) lists, rank_score + lam * deposited-by-Enamine (z per query).
Rows: W1 top-25 plus truth rows (dep_rows). Exact for the truth's RR among these rows (rivals beyond 25 cannot
pass the truth unless the flag lifts them: an optimistic bound for lam > 0). Prediction: e180 C2 +.02-.05; np 0."""
import polars as pl

OUT = "data/tmp/rethink_20261120"
rows = pl.read_parquet(f"{OUT}/dep_rows.parquet")
ena = pl.read_parquet(f"{OUT}/dep_ik14_source.parquet").filter(pl.col("source") == "Enamine").select("ik14").unique().with_columns(ena=pl.lit(1.0))
sc = pl.read_parquet("data/eval_v2g/ranked_v3frag_g_s2.parquet", columns=["qid", "ik14", "rank_score"]).join(rows.select("qid", "ik14"), on=["qid", "ik14"], how="semi")
r = rows.join(sc, on=["qid", "ik14"]).join(ena, on="ik14", how="left").fill_null(0.0, matches_supertype=False).with_columns(pl.col("ena").fill_null(0.0))
r = r.with_columns(z=(pl.col("rank_score") - pl.col("rank_score").mean().over("qid")) / (pl.col("rank_score").std().over("qid") + 1e-9))
for lam in [0, .25, .5, 1, 2]:
    t = r.with_columns(s=pl.col("z") + lam * pl.col("ena")).with_columns(rk=pl.col("s").rank("min", descending=True).over("qid"))
    h = t.filter("is_true").group_by("qid", "pool", "cls").agg(pl.col("rk").min()).with_columns(rr=pl.when(pl.col("rk") <= 25).then(1 / pl.col("rk")).otherwise(0))
    print(lam, h.group_by("pool", "cls").agg(pl.len(), pl.col("rr").mean().round(4)).sort("pool", "cls").rows())
