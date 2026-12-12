from __future__ import annotations

from pathlib import Path

import polars as pl


def read_queries(path: Path) -> pl.DataFrame:
    queries = pl.read_parquet(path)
    return queries if "qid" in queries.columns else queries.with_row_index("qid")
