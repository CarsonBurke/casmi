"""Assemble fixed candidate slates from independently issued proposal tapes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import index

import polars as pl

METRIC_KEY = "metric_key"
SOURCE_RANK = "source_rank"
QUERY_COLUMNS = ("qid",)


@dataclass(frozen=True)
class UnionSource:
    """One source's ranked candidates and optional scalar evidence columns.

    Rows carry query identity, metric_key and the original one-based source_rank.
    For generated sources, only rows marked issued by the generator are eligible.
    The limit counts distinct eligible keys and preserves their original ranks.
    """

    rows: pl.DataFrame
    limit: int | None = None
    evidence: tuple[str, ...] = ()


def _identity(rows: pl.DataFrame, query_columns: Sequence[str]) -> None:
    key = rows[METRIC_KEY]
    if key.dtype != pl.String or not key.str.contains(r"^[A-Z]{14}$").fill_null(False).all():
        raise ValueError("every candidate must carry an exact CASMI metric key")
    if any(rows[col].null_count() for col in query_columns):
        raise ValueError("candidate query identity must be complete")


def _cast_query_columns(
    rows: pl.DataFrame, schema: pl.Schema, query_columns: Sequence[str],
) -> pl.DataFrame:
    # Archived panels carry different integer widths for qid. Cast losslessly to
    # the signed roster's representation before testing identity.
    casts = []
    for col in query_columns:
        actual, expected = rows.schema[col], schema[col]
        if actual == expected:
            continue
        if not (actual.is_integer() and expected.is_integer()):
            raise ValueError(f"query column {col} must match the signed identity type")
        casts.append(pl.col(col).cast(expected))
    return rows.with_columns(casts) if casts else rows


def _checked_roster_rows(
    rows: pl.DataFrame, roster: pl.DataFrame, query_columns: Sequence[str],
) -> pl.DataFrame:
    rows = _cast_query_columns(rows, roster.schema, query_columns)
    _identity(rows, query_columns)
    if not rows.select(*query_columns).unique().join(roster, on=query_columns, how="anti").is_empty():
        raise ValueError("candidate or exclusion rows fall outside the query roster")
    return rows


def _source_rows(
    source: UnionSource, name: str, query_columns: Sequence[str], roster: pl.DataFrame,
    excluded: pl.DataFrame | None,
) -> pl.DataFrame:
    key = (*query_columns, METRIC_KEY)
    inputs = (*key, SOURCE_RANK, *source.evidence)
    if excluded is None:
        if source.rows.schema.get("issued") != pl.Boolean or source.rows["issued"].null_count():
            raise ValueError(f"{name}: generated candidates need a complete Boolean issued witness")
        rows = source.rows.select(*inputs, "issued").filter("issued").drop("issued")
    else:
        rows = source.rows.select(*inputs)
    rows = _checked_roster_rows(rows, roster, query_columns)
    rank = rows[SOURCE_RANK]
    if not rank.dtype.is_integer() or rank.null_count() or (rank <= 0).any():
        raise ValueError(f"{name}: source ranks must be positive integers")
    if excluded is not None and not excluded.is_empty():
        rows = rows.join(excluded, on=key, how="anti")

    # First occurrence of a key is its best eligible route/drawing. Sorting the
    # selected evidence breaks equal-rank drawing ties independently of tape order.
    rows = rows.sort(*query_columns, SOURCE_RANK, METRIC_KEY, *source.evidence, nulls_last=True)
    rows = rows.unique(key, keep="first", maintain_order=True)
    if source.limit is not None:
        limit = index(source.limit)
        if limit <= 0:
            raise ValueError(f"{name}: candidate limit must be positive")
        rows = rows.filter(pl.col(METRIC_KEY).cum_count().over(query_columns) <= limit)
    return rows.rename({SOURCE_RANK: f"{name}_rank"})


def assemble_union(
    roster: pl.DataFrame,
    *,
    catalogue: Mapping[str, UnionSource],
    generated: Mapping[str, UnionSource],
    catalogue_exclusions: pl.DataFrame,
    query_columns: Sequence[str] = QUERY_COLUMNS,
) -> pl.DataFrame:
    """Build one sorted row per query and metric key with sparse source ranks.

    The caller supplies per-query catalogue exclusions from its signed protocol,
    including an explicitly empty table where no mask applies. Catalogue offers
    for an excluded key leave no rank or evidence, even when a generated offer
    independently reaches it. Apply the same exclusions upstream when scoring
    or truncating a catalogue tape. The roster defines the query universe and is
    kept by the caller for recall/MRR denominators, including empty slates.
    """
    query_columns = tuple(query_columns)
    if not query_columns or len(set(query_columns)) != len(query_columns) or METRIC_KEY in query_columns:
        raise ValueError("query columns must be distinct and independent of the metric key")
    key = (*query_columns, METRIC_KEY)
    roster = roster.select(*query_columns)
    if roster.is_duplicated().any() or any(roster[col].null_count() for col in query_columns):
        raise ValueError("roster query identity must be unique and complete")
    if catalogue.keys() & generated.keys() or not (catalogue or generated):
        raise ValueError("the union needs at least one uniquely named source")
    exclusions = _checked_roster_rows(catalogue_exclusions.select(*key), roster, query_columns)
    if exclusions.is_duplicated().any():
        raise ValueError("catalogue exclusions repeat a query and metric key")
    sources = {**catalogue, **generated}
    if any(re.fullmatch(r"[a-z][a-z0-9_]*", name) is None for name in sources):
        raise ValueError("source names must be lowercase identifiers")
    columns = [
        *key, SOURCE_RANK, "issued", *(f"{name}_rank" for name in sources),
        *(col for source in sources.values() for col in source.evidence),
    ]
    if len(set(columns)) != len(columns):
        raise ValueError("source evidence columns must be distinct from identity, ranks and each other")

    tables = [
        _source_rows(source, name, query_columns, roster, exclusions if name in catalogue else None)
        for name, source in sources.items()
    ]
    slate = pl.concat([table.select(*key) for table in tables], how="vertical").unique()
    for table in tables:
        slate = slate.join(table, on=key, how="left", validate="1:1")
    return slate.sort(*key)


def join_union_scores(
    slate: pl.DataFrame,
    scores: pl.DataFrame,
    columns: Sequence[str],
    *,
    query_columns: Sequence[str] = QUERY_COLUMNS,
) -> pl.DataFrame:
    """Attach one evidence view by key in fixed slate order.

    Missing scores stay null. Calling this on the same slate for the right and
    wrong spectra yields exactly the same candidate keys in the same order.
    """
    key = (*query_columns, METRIC_KEY)
    if len(set(columns)) != len(columns) or set(columns).intersection(slate.columns):
        raise ValueError("score columns must be distinct and disjoint from the slate")
    scores = _cast_query_columns(scores.select(*key, *columns), slate.schema, query_columns)
    _identity(scores, query_columns)
    return slate.join(scores, on=key, how="left", validate="1:1", maintain_order="left")
