"""Where W1's pipeline holds each bench v3 dev C3 truth (CPU): the trace behind omni-full's `recall_by_pool`.

Bench v3 dev rows are W1's stage-1 shortlist (`pool_row >= 0`, a stage-1 score) plus c2's written rows
(`pool_row = -1`, `written`, no stage-1 score). Per C3 query, `bench`: the truth key among shortlist rows
(`shortlist`), only among written rows (`written_only`), or neither (`none`); `in_v2g_pool`: a truth row in W1's pool
(`data/eval_v2g/pool.parquet`, generated rows labelled by metric key); `generated`/`guided`: which generator made it.
Then, for in-pool truths that missed the shortlist, the truth's stage-1 rank in its pool
(`ranked_v3_frag_hn_nosid.parquet`, the full stage-1 table the shortlist's top 500 come from).

    c3_trace.py OUT.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/bench/v3/dev"
EVAL = ROOT / "data/eval_v2g"


def main(out: Path) -> None:
    q = pl.read_parquet(BENCH / "queries.parquet")
    off, key, pool_row = (np.load(BENCH / f"{n}.npy", mmap_mode="r") for n in ("query_off", "key", "pool_row"))
    qi = np.repeat(np.arange(len(off) - 1), np.diff(off))
    t = np.asarray(key) == np.array(q["truth_key"].fill_null("").to_list(), "S14")[qi]
    listed = pl.DataFrame({"qid": q["qid"].to_numpy()[qi[t]], "listed": np.asarray(pool_row)[t] >= 0}).group_by(
        "qid").agg(pl.col("listed").any())
    c3 = q.filter(pl.col("cls") == "C3")
    truth = (pl.scan_parquet(EVAL / "pool.parquet").filter(pl.col("qid").is_in(c3["qid"].implode()) & pl.col("is_true"))
             .group_by("qid").agg(true_rows=pl.len(), generated=pl.col("generated").any(), guided=pl.col("guided").any())
             .collect())
    res = c3.select("qid", "pool").join(listed, on="qid", how="left").join(truth, on="qid", how="left").with_columns(
        bench=pl.when(pl.col("listed")).then(pl.lit("shortlist")).when(pl.col("listed").is_not_null())
        .then(pl.lit("written_only")).otherwise(pl.lit("none")),
        in_v2g_pool=pl.col("true_rows").is_not_null())
    cut = res.filter(pl.col("in_v2g_pool") & (pl.col("bench") != "shortlist"))["qid"]
    ranks = (pl.scan_parquet(EVAL / "ranked_v3_frag_hn_nosid.parquet").filter(pl.col("qid").is_in(cut.implode())).collect()
             .with_columns(rank=pl.col("rank_score").rank("min", descending=True).over("qid"), pool_rows=pl.len().over("qid"))
             .filter("is_true").group_by("qid").agg(stage1_rank=pl.col("rank").min(), pool_rows=pl.col("pool_rows").first()))
    res = res.join(ranks, on="qid", how="left")
    res.write_parquet(out)
    with pl.Config(tbl_rows=40):
        print(res.group_by("pool", "bench", "in_v2g_pool").len().sort("pool", "bench", "in_v2g_pool"))
        print(res.filter(pl.col("stage1_rank").is_not_null()).sort("pool", "stage1_rank"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
