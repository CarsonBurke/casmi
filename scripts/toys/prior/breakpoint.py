"""Where the structure prior breaks: job-2 AUC (truth above confusable non-catalogue rivals) by the truth's distance
to the catalogue (nearest catalogue NP similarity, the truth itself removed: knn variant s), pooled over panels
L, M, N (X kept apart: popular). Writes breakpoint.parquet and prints the table.

    PYTHONPATH=src python scripts/toys/prior/breakpoint.py
"""

import numpy as np
import polars as pl

from casmi.studies import prior as pr

OUT = "data/tmp/toys_20261119/prior/"
DESIGNS = ["np_likeness", "np_linear", "np_mlp", "knn_s_top", "knn_x_n6", "writerA_prior"]
BINS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

if __name__ == "__main__":
    Q = pl.read_parquet(OUT + "queries.parquet", columns=["q", "panel"])
    z = np.load(OUT + "knn_np.npz")
    t = z["row"] < 0
    near = np.zeros(len(Q))
    near[z["q"][t]] = z["top"][t, 0]
    R = pl.read_parquet(OUT + "rivals.parquet", columns=["q", "row", "tan", "np"]).filter(
        (pl.col("tan") > 0.3) & ~pl.col("np")
    )
    q = R["q"].to_numpy()
    lab = np.array(["<.4", ".4-.5", ".5-.6", ".6-.7", ".7-.8", ".8-.9", ">=.9"])[np.digitize(near, BINS)]
    group = np.where(Q["panel"].to_numpy() == "X", "X", "LMN")
    rows = []
    for d in DESIGNS:
        if d == "np_likeness":
            s = pl.read_parquet(OUT + "score_npl.parquet")
            ts = np.full(len(Q), np.nan)
            tt = s.filter(kind="t")
            ts[tt["id"].to_numpy()] = tt["score"].to_numpy()
            rs = (
                R.select("row")
                .join(
                    s.filter(kind="r").select(pl.col("id").alias("row"), "score"),
                    on="row",
                    how="left",
                    maintain_order="left",
                )["score"]
                .fill_null(np.nan)
                .to_numpy()
            )
        else:
            s = pl.read_parquet(OUT + f"score_{d}.parquet")
            ts = np.full(len(Q), np.nan)
            tt = s.filter(pl.col("row") < 0)
            ts[tt["q"].to_numpy()] = tt["score"].to_numpy()
            rs = (
                R.select(pl.col("q").cast(pl.Int32), "row")
                .join(s.filter(pl.col("row") >= 0), on=["q", "row"], how="left", maintain_order="left")[
                    "score"
                ]
                .fill_null(np.nan)
                .to_numpy()
            )
        a = pr.above(ts[q], rs)
        ok = np.isfinite(ts[q])
        df = pl.DataFrame({"g": group[q], "bin": lab[q], "win": 1 - a, "q": q})
        rows.append(
            df.filter(pl.Series(ok))
            .group_by("g", "bin")
            .agg(pl.col("win").mean().alias(d), pl.col("q").n_unique().alias(f"nq_{d}"))
        )
    T = rows[0]
    for r in rows[1:]:
        T = T.join(r, on=["g", "bin"], how="full", coalesce=True)
    T = T.sort("g", "bin")
    T.write_parquet(OUT + "breakpoint.parquet")
    with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=3, tbl_width_chars=250):
        print(T.select("g", "bin", "nq_np_mlp", "nq_writerA_prior", *DESIGNS))
