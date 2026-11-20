"""The metric representative of a query's truth among its accepted drawings (several truth rows per query).

The query key's drawing (InChIKey-14 of `queries.key`) where it is listed, else W1's highest-ranked truth row. Every
paired read uses this one row per query, and weights queries equally (pairs averaged within a query first).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")


def representative(c: pl.DataFrame) -> pl.DataFrame:
    """`c` (qid, ik14, role, rank_score, ...) with its truth rows cut to one per query: the representative."""
    qk = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").select("qid", qk=pl.col("key").str.slice(0, 14))
    t = (c.filter(pl.col("role") == "truth").join(qk, on="qid", how="left")
         .sort(["qid", (pl.col("ik14") == pl.col("qk")).cast(pl.Int8), "rank_score"], descending=[False, True, True])
         .group_by("qid", maintain_order=True).first().drop("qk"))
    return pl.concat([c.filter(pl.col("role") != "truth"), t.select(c.columns)])


def per_query(df: pl.DataFrame, by: list[str], exprs: list[pl.Expr]) -> pl.DataFrame:
    """Means of `exprs` over each query's rows, then over queries (equal query weight), by `by`; with the count of
    distinct queries."""
    return (df.group_by("qid", *by).agg(exprs).group_by(by).agg(pl.len().alias("queries"), pl.all().exclude("qid", "queries").mean())
            .sort(by))
