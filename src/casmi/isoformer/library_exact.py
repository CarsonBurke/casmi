"""Pool complete scan evidence for spectrally admitted exact library owners."""

from __future__ import annotations

import polars as pl

CANDIDATE = ("bag_id", "row", "key")
SCAN = (*CANDIDATE, "query_row")


def pool_exact_scans(matches: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    """Average the best measured reference per query scan over its whole bag.

    All matches must already carry the exact owner, spectrum admission and
    copy guards. Returned rows exist only for candidates with measured
    evidence. Scores live on [0, 1], with an uncovered query scan contributing
    zero. Replicating a reference scan cannot change the pool.
    """
    queries = bags.select("bag_id", "spectra").explode("spectra", empty_as_null=False).rename(
        {"spectra": "query_row"}).cast({"query_row": matches.schema["query_row"]})
    if queries.select("bag_id", "query_row").is_duplicated().any() or queries["query_row"].null_count():
        raise ValueError("exact comparison requires each physical query acquisition once")
    scans = ("bag_id", "query_row")
    matched = matches.filter(pl.col("cosine").is_not_null())
    if (matched.join(queries, on=scans, how="anti").height
            or not matched.select(pl.col("cosine").is_between(0.0, 1.0).all()).item()):
        raise ValueError("exact comparison received a foreign acquisition or invalid cosine")
    n_scan = queries.group_by("bag_id").len(name="n_scans")
    best = matched.group_by(*SCAN).agg(pl.col("cosine").max())
    return (best.group_by(*CANDIDATE).agg(pl.col("cosine").sum())
            .join(n_scan, on="bag_id", validate="m:1")
            .select(*CANDIDATE, exact_score=pl.col("cosine") / pl.col("n_scans"))
            .sort(*CANDIDATE))
