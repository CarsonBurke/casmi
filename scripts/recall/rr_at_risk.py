"""RR mass at risk from a first-stage cut (R1b, exposed): the W1 stage-2 RR@25 of truths the exposed cross head or
two-tower would cut at K, on the served eval pool. Reads exposed_per_query.parquet (decompose_exposed.py)."""
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
out = Path(sys.argv[1])
r = pl.read_parquet(ROOT / "data/eval_v2g/ranked_v3frag_g_s2.parquet", columns=["qid", "ik14", "is_true", "rank_score"])
r = r.with_columns(pl.col("ik14").hash().alias("ik")).drop("ik14")
ident = r.group_by("qid", "ik").agg(pl.col("is_true").any(), pl.col("rank_score").max())
del r
t = ident.filter("is_true").group_by("qid").agg(pl.col("rank_score").max().alias("t_s"))
above = ident.filter(~pl.col("is_true")).join(t, on="qid").group_by("qid").agg(
    (pl.col("rank_score") > pl.col("t_s")).sum().alias("s2_above"))
q = pl.read_parquet(out / "exposed_per_query.parquet").join(above, on="qid", how="left").join(t, on="qid", how="left")
q = q.with_columns(rr=pl.when(pl.col("t_s").is_null() | pl.col("t_s").is_nan()).then(0.0)
                   .when(pl.col("s2_above") < 25).then(1.0 / (pl.col("s2_above") + 1)).otherwise(0.0))
res = {"n": q.height, "s2_rr_all": round(q["rr"].mean(), 4), "t_s_missing": int(q["t_s"].is_null().sum() + q["t_s"].is_nan().sum())}
for s in ("inv", "xe"):
    for k in (500, 1000, 2000, 3000, 5000):
        cut = q.filter(pl.col(f"{s}_above") >= k)
        res[f"{s}@{k}"] = {"cut": cut.height, "rr_mass_per_query": round(cut["rr"].sum() / q.height, 5),
                           "cut_rr_mean": round(cut["rr"].mean(), 4) if cut.height else None}
(out / "rr_at_risk.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
