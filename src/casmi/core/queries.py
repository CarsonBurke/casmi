"""Query tables (eval queries from casmi.data.splits, test queries from casmi.data.test_set)."""

from __future__ import annotations

from pathlib import Path

import polars as pl


def read_queries(path: Path) -> pl.DataFrame:
    """A queries table with its `qid`: the row index, unless the table carries its own (a subset of
    another table keeps the original ids, which every stage's outputs are keyed by)."""
    queries = pl.read_parquet(path)
    return queries if "qid" in queries.columns else queries.with_row_index("qid")
