"""Ranking metrics for candidate tables: MRR@25 per pool and class, and the class-mix headline."""

from __future__ import annotations

import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.metric import MAX_RANK

HEADLINE_POOLS = ("np", "pub")


def true_ranks(cands: pl.DataFrame, score: str | pl.Expr) -> pl.DataFrame:
    """Rank of the true structure per query (ties count half); queries without it are absent.

    `cands` has a boolean `is_true` column; several rows may be true (tautomeric forms of the answer
    under different standard InChIKeys). The best-scored true row counts, and other true rows never
    push it down, as in a submission where tautomers are merged.
    """
    expr = pl.col(score) if isinstance(score, str) else score
    scored = cands.select("qid", "is_true", expr.cast(pl.Float64).fill_nan(None).fill_null(-float("inf")).alias("s"))
    truth = scored.filter(pl.col("is_true")).group_by("qid").agg(pl.col("s").max().alias("s_true"))
    return (
        scored.filter(~pl.col("is_true"))
        .join(truth, on="qid", how="right")
        .group_by("qid")
        .agg((1 + (pl.col("s") > pl.col("s_true")).sum() + 0.5 * (pl.col("s") == pl.col("s_true")).sum()).alias("rank"))
    )


def report(cands: pl.DataFrame, queries: pl.DataFrame, score: str | pl.Expr) -> tuple[pl.DataFrame, float]:
    """Per (pool, class) MRR@25, top-1 and candidate recall; plus the headline: the class-mix-weighted
    MRR of each headline pool (np: test chemistry and instrument, pub: test chemistry, more power),
    averaged over the pools.

    `queries` has qid, pool, cls. Queries without the true structure among candidates score 0.
    """
    ranks = true_ranks(cands, score)
    q = queries.select("qid", "pool", "cls").join(ranks, on="qid", how="left").with_columns(
        rr=pl.when(pl.col("rank") <= MAX_RANK).then(1.0 / pl.col("rank")).otherwise(0.0),
        top1=(pl.col("rank") <= 1).fill_null(False),
        found=pl.col("rank").is_not_null(),
    )
    table = (
        q.group_by("pool", "cls")
        .agg(pl.len().alias("n"), pl.col("rr").mean().alias("mrr"), pl.col("top1").mean(), pl.col("found").mean().alias("recall"))
        .sort("pool", "cls")
    )
    mrr = {(p, c): v for p, c, v in table.select("pool", "cls", "mrr").iter_rows()}
    headline = sum(
        sum(w * mrr.get((pool, c), 0.0) for c, w in CLASS_MIX.items()) for pool in HEADLINE_POOLS
    ) / len(HEADLINE_POOLS)
    return table, headline
