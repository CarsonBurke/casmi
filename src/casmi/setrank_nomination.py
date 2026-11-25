"""Label-blind, key-deduplicated nomination across independent score channels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from operator import index

import polars as pl

from casmi.setrank_features import MAX_CANDIDATES

KEY = ("qid", "mkey")
RRF_OFFSET = 60


def nominate(rows: pl.DataFrame, readers: Sequence[str], *, limit: int = MAX_CANDIDATES,
             identity: str = "mkey") -> pl.DataFrame:
    """Rank keys by best reader rank, breaking ties by reciprocal rank fusion."""
    return nominate_many(rows, {"union": readers}, limit=limit, identity=identity)["union"]


def nominate_many(rows: pl.DataFrame, arms: Mapping[str, Sequence[str]], *,
                  limit: int = MAX_CANDIDATES, identity: str = "mkey") -> dict[str, pl.DataFrame]:
    """Evaluate reader unions sharing one exact-key ranking per channel.

    Larger scores are better. Nonfinite scores abstain, and ties receive the
    worst rank of the tied block. Each reader ranks a metric key at its best
    drawing. The first best-ranking reader supplies the physical drawing.
    The final key tiebreak is independent of source row order.
    """
    limit = index(limit)
    if not 1 <= limit <= MAX_CANDIDATES:
        raise ValueError(f"nomination limit must be between 1 and {MAX_CANDIDATES}")
    if not arms or any(not readers or len(set(readers)) != len(readers) for readers in arms.values()):
        raise ValueError("nomination needs distinct score channels")
    readers = tuple(dict.fromkeys(c for channels in arms.values() for c in channels))
    key = ("qid", identity)
    if set(readers) & {*key, "mkey", "ik14"}:
        raise ValueError("identity columns cannot supply nomination scores")
    pattern = r"^[A-Z]{14}$" if identity == "mkey" else r"^.+$"
    if rows.schema[identity] != pl.String or not rows[identity].str.contains(pattern).fill_null(False).all():
        raise ValueError("all nominated draws must have exact CASMI metric keys")
    if rows.select("qid", "ik14").is_duplicated().any() or rows["ik14"].null_count() or rows["qid"].null_count():
        raise ValueError("each physical drawing needs a unique (qid, ik14)")
    if rows.is_empty():
        return dict.fromkeys(arms, rows.with_columns(nomination_rank=pl.lit(None, dtype=pl.UInt32)))

    indexed = rows.sort("ik14").with_row_index("_row")
    keys = (
        indexed.select(*key, "_row", *(pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c in readers))
        .group_by(*key)
        .agg(*(pl.col(c).max().alias(c) for c in readers),
             *(pl.col("_row").filter(pl.col(c) == pl.col(c).max()).min().alias(f"_row_{i}")
               for i, c in enumerate(readers)))
    )
    rank_names = {c: f"_rank_{i}" for i, c in enumerate(readers)}
    row_names = {c: f"_row_{i}" for i, c in enumerate(readers)}
    keys = keys.with_columns(
        pl.col(c).rank(method="max", descending=True).over("qid").alias(rank)
        for c, rank in rank_names.items()
    )
    result = {}
    for name, channels in arms.items():
        ranks = [rank_names[c] for c in channels]
        votes = keys.select(*key, *ranks, *(row_names[c] for c in channels)).with_columns(
            _best=pl.min_horizontal(*ranks),
            _rrf=pl.sum_horizontal((1.0 / (RRF_OFFSET + pl.col(rank))).fill_null(0.0) for rank in ranks),
        ).filter(pl.col("_best").is_not_null())
        chosen = votes.select(
            *key, "_best", "_rrf",
            _row=pl.coalesce(pl.when(pl.col(rank_names[c]) == pl.col("_best")).then(pl.col(row_names[c]))
                             for c in channels),
        )
        # Live keys are equivalence-class labels. Their deterministic tie order is the representative's ik14.
        tie = identity if identity == "mkey" else "_row"
        selected = (chosen.sort(["qid", "_best", "_rrf", tie], descending=[False, False, True, False])
                    .group_by("qid", maintain_order=True).head(limit)
                    .with_columns(nomination_rank=pl.col("_row").cum_count().over("qid")))
        result[name] = indexed.join(selected.select("_row", "nomination_rank"), on="_row", how="inner",
                                    validate="1:1", maintain_order="right").drop("_row")
    return result
