"""Read T-B runs: per arm, RR@25 overall, by Tanimoto band, core, popularity, nn_train and class; the band ceiling;
the share of failures whose top rival is a training query's truth (`known_top`).

    python scripts/toys/discriminate/analyze.py RUN [RUN ...]       # runs/<name>/test.parquet (fold reads concat)

Ceiling (spectrum-only, per query): toy-observe's e180 per-pair replicate confusion by Tanimoto band (<.3 .0007,
.3-.5 .010, .5-.7 .076, .7-.85 .196, >=.85 .63) applied to every rival of the query's list, independent; the
truth's rank is 1 + the confused count (Poisson-binomial, exact by convolution, capped at 25 for RR@25).
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/toys_20261119/discriminate"
EDGES = np.array([0.3, 0.5, 0.7, 0.85])
RATES = np.array([0.0007, 0.010, 0.076, 0.196, 0.63])


def band_ceiling() -> pl.DataFrame:
    """Per qid the expected RR@25 when each rival is confused independently at its band's rate."""
    lists = pl.read_parquet(OUT / "lists.parquet", columns=["qid", "is_true", "tan"]).filter(~pl.col("is_true"))
    out = []
    for (qid,), g in lists.group_by(["qid"]):
        p = RATES[np.searchsorted(EDGES, g["tan"].to_numpy(), side="right")]
        dist = np.zeros(26)
        dist[0] = 1.0
        for x in p:  # convolution, truncated at 25 confusers
            dist[1:] = dist[1:] * (1 - x) + dist[:-1] * x
            dist[0] *= 1 - x
        rr = (dist[:25] / np.arange(1, 26)).sum()
        out.append((qid, rr, p.sum()))
    return pl.DataFrame(out, schema={"qid": pl.UInt32, "ceiling": pl.Float64, "confusers": pl.Float64}, orient="row")


def frame(runs: list[str]) -> pl.DataFrame:
    parts = []
    for r in runs:
        files = sorted((OUT / "runs").glob(f"{r}/test.parquet")) or sorted((OUT / "runs").glob(f"{r}*/test.parquet"))
        for f in files:
            parts.append(pl.read_parquet(f).with_columns(arm=pl.lit(r)))
    return pl.concat(parts, how="diagonal_relaxed")


def main() -> None:
    q = pl.read_parquet(OUT / "queries.parquet").select("qid", "mol_id", "tier", "cl", "nn_train", "nn_D", "row", "eval_pool", "fold")
    riv = pl.read_parquet(OUT / "rivals.parquet", columns=["row", "pc_literature"])
    q = q.join(riv, on="row", how="left")
    df = frame(sys.argv[1:]).with_columns(pl.col("qid").cast(pl.UInt32)).join(q, on="qid", how="left")
    # is the top rival of a failure the truth of a training query (a D truth of another fold)?
    cands = pl.read_parquet(OUT / "cands.parquet", columns=["row"]).with_row_index("cand")
    dfold = q.filter(pl.col("tier") == "D").select(pl.col("row").alias("top_row"), pl.col("fold").alias("top_fold"))
    df = df.with_columns(top=pl.col("top_cands").list.first()).join(cands.rename({"cand": "top", "row": "top_row"}), on="top", how="left")
    df = df.join(dfold, on="top_row", how="left").with_columns(
        known_top=(pl.col("better_all") > 0) & pl.col("top_fold").is_not_null() & (pl.col("top_fold") != pl.col("fold").fill_null(-1)))
    ceil = band_ceiling()
    df = df.join(ceil, on="qid", how="left")
    df = df.with_columns(
        pop=pl.col("pc_literature").fill_null(0).cut([0.5, 10, 100], labels=["0", "1-10", "11-100", ">100"]),
        nn=pl.col("nn_train").cut([0.6, 0.8], labels=["<.6", ".6-.8", ".8-.9"]))
    agg = [pl.len().alias("n"), pl.col("rr_all").mean().round(3).alias("rr"), (pl.col("better_all") == 0).mean().round(3).alias("top1"),
           pl.col("rr_far").mean().round(3).alias("far"), pl.col("rr_mid").mean().round(3).alias("mid"),
           pl.col("rr_near").mean().round(3).alias("near"), pl.col("rr_core").mean().round(3).alias("core"),
           pl.col("ceiling").mean().round(3).alias("ceil"),
           (pl.col("known_top").sum() / (pl.col("better_all") > 0).sum()).round(3).alias("known_top")]
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(20)
    print(df.group_by("arm", "tier").agg(agg).sort("tier", "arm"))
    d = df.filter(pl.col("tier") == "D")
    for by in ("pop", "nn", "cl"):
        print(d.group_by("arm", by).agg(agg).filter(pl.col("n") >= 15).sort(by, "arm"))
    print(d.filter(pl.col("eval_pool").is_not_null()).group_by("arm", "eval_pool").agg(agg).sort("eval_pool", "arm"))


if __name__ == "__main__":
    main()
