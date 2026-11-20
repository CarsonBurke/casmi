"""How much of W1's C2 loss is generated rivals: RR when W1's score is tilted by -delta on generated rows (all
formulas), per pool x class. Writes per-query RR arms for the judge (rr_gen{delta}.parquet)."""
import sys
from pathlib import Path
import numpy as np
import polars as pl
from casmi.metric import expected_rr

d = Path(sys.argv[1])
s = pl.read_parquet(d / "serving.parquet", columns=["qid", "is_true", "rank_score", "rank_score_non_np", "generated"])
q = pl.read_parquet("data/splits/queries.parquet").with_row_index("qid").select("qid", "pool", "cls")
arms = q.select("qid")
for delta in (0.0, 0.5, 1.0, 2.0, 4.0, 1e6):
    for col, suf in (("rank_score", ""), ("rank_score_non_np", "_clr")):
        x = s.with_columns(v=pl.col(col) - delta * pl.col("generated").cast(pl.Float64))
        t = x.filter("is_true").group_by("qid").agg(tv=pl.col("v").max())
        b = x.join(t, on="qid").filter(~pl.col("is_true")).group_by("qid").agg(
            better=(pl.col("v") > pl.col("tv")).sum(), tied=(pl.col("v") == pl.col("tv")).sum())
        b = t.select("qid").join(b, on="qid", how="left").fill_null(0)
        rr = expected_rr(b["better"].to_numpy().astype(np.int64), b["tied"].to_numpy().astype(np.int64))
        name = f"g{delta:g}{suf}" if delta < 1e5 else f"ginf{suf}"
        arms = arms.join(pl.DataFrame({"qid": b["qid"], name: rr}), on="qid", how="left").with_columns(pl.col(name).fill_null(0.0))
arms.write_parquet(d / "rr_gen.parquet")
cols = [c for c in arms.columns if c != "qid" and not c.endswith("_clr")]
print(arms.join(q, on="qid").group_by("pool", "cls").agg(pl.len(), *[pl.col(c).mean().round(3) for c in cols]).sort("pool", "cls"))
