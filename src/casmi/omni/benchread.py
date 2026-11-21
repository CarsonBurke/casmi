"""Project per-(query, metric key) scores onto the candidate bench's packed rows.

Omni's evaluation reads (`casmi.omni.evaluate`) score W1's same-formula shortlist, keyed by bench `qid` and metric
key. `python -m casmi.bench PACK casmi.omni.benchread:loader --batch --checkpoint SCORES.parquet` reads such a table
on the bench's identical rows; rows the table lacks (c2's writes, keys outside W1's shortlist) are unscored (NaN).
The table may carry several score columns; `column=` picks one (default `score`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi.bench import Bench


def project(bench: Bench, table: pl.DataFrame, column: str) -> np.ndarray:
    """One score per packed row: the table's score for the row's (qid, metric key), NaN where absent."""
    qid = np.repeat(bench.queries["qid"].to_numpy(), np.diff(bench.query_off))
    rows = pl.DataFrame({"qid": qid.astype(np.uint32), "ik14": bench.rows["key"].astype("U14")})
    best = table.group_by("qid", "ik14").agg(pl.col(column).max().alias("s"))
    joined = rows.with_row_index("i").join(best, on=["qid", "ik14"], how="left").sort("i")
    return joined["s"].fill_nan(None).to_numpy().astype(np.float64)


def loader(path: Path, bench: Bench):
    column = os.environ.get("OMNI_BENCH_COLUMN", "score")
    table = pl.read_parquet(path).select("qid", "ik14", pl.col(column).cast(pl.Float64))
    return lambda b, roster: project(b, table, column)
