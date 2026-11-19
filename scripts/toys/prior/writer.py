"""D3: the c2-recipe writer A's spectrum-free pass q(G | f) (trained under the novel_z hold-out, K1's model) on
panel N, joined to the panel by (mol id, store row). Output score_writerA_prior.parquet (q, row; -1 = truth)."""

import numpy as np
import polars as pl

OUT = "data/tmp/toys_20261119/prior/"
RUN = "/home/marvin/Documents/repositories/casmi/runs/aligned/ab/novel-z/holdout_bucket/scores/"
TABLE = "data/aligned/cands_holdout/table.parquet"

if __name__ == "__main__":
    t = pl.read_parquet(TABLE, columns=["qid", "ik14", "is_true", "row"])
    a = pl.read_parquet(RUN + "writer_prior.parquet", columns=["qid", "ik14", "score"])
    assert a.height == t.height and (a["qid"] == t["qid"]).all() and (a["ik14"] == t["ik14"]).all()
    t = t.with_columns(score=a["score"])
    Q = pl.read_parquet(OUT + "queries.parquet", columns=["q", "panel", "qid"]).filter(panel="N")
    t = t.join(Q.select(pl.col("qid").cast(pl.UInt32), "q"), on="qid", how="inner")
    t = t.with_columns(row=pl.when("is_true").then(-1).otherwise("row"))
    R = pl.read_parquet(OUT + "rivals.parquet", columns=["q", "row"]).join(
        Q.select(pl.col("q").cast(pl.Int32)), on="q"
    )
    s = t.select(pl.col("q").cast(pl.Int32), "row", pl.col("score").cast(pl.Float64))
    cover = R.join(s, on=["q", "row"], how="left")
    print(
        "panel N rivals",
        R.height,
        "with a writer score",
        cover["score"].is_not_null().sum(),
        "| table rows not panel rivals",
        s.filter(pl.col("row") >= 0).join(R, on=["q", "row"], how="anti").height,
        "| truths",
        s.filter(pl.col("row") < 0).height,
        "non-finite",
        (~np.isfinite(s["score"].to_numpy())).sum(),
    )
    s.write_parquet(OUT + "score_writerA_prior.parquet")
