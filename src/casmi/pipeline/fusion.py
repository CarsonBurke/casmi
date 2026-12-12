from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

GROUP = ("qid", "formula")


def last(score: str) -> pl.Expr:
    low = pl.col(score).min()
    return pl.col(score).fill_null(low - low.abs() - 1).fill_null(0.0)


def z(score: str, group: Sequence[str] = GROUP) -> pl.Expr:
    x = pl.col(score)
    return ((x - x.mean().over(group)) / x.std().over(group).fill_null(0).replace(0, 1)).fill_null(0)


def reordered(t: pl.DataFrame, ranks: Sequence[str], scores: Sequence[str], group: Sequence[str] = GROUP) -> pl.DataFrame:
    group = list(group)
    groups = t.select(group).unique(maintain_order=True).with_row_index("gid")
    gid = (t.select(group).join(groups, on=group, how="left", maintain_order="left", nulls_equal=True)["gid"]
           .to_numpy().astype(np.int64))
    rows = np.flatnonzero(t.select(pl.col(scores[0]).is_not_null().any().over(group)).to_series().to_numpy())
    if not len(rows):
        raise ValueError("no row has a score: the scores share no key with the table")
    g = gid[rows]
    out = []
    for c, score in zip(ranks, scores, strict=True):
        key = t.select(last(score)).to_series().to_numpy()
        by_score = rows[np.lexsort((-key[rows], g))]
        start = np.r_[True, (gid[by_score][1:] != gid[by_score][:-1]) | (key[by_score][1:] != key[by_score][:-1])]
        block = np.cumsum(start) - 1
        v = t[c].to_numpy().astype(np.float64)
        sorted_v = v[rows[np.lexsort((-v[rows], g))]]
        first = np.flatnonzero(start)
        lo, hi = np.minimum.reduceat(sorted_v, first), np.maximum.reduceat(sorted_v, first)
        mean = np.where(lo == hi, lo, np.add.reduceat(sorted_v, first) / np.diff(np.r_[first, len(sorted_v)]))
        new = v.copy()
        new[by_score] = mean[block]
        out.append(pl.Series(c, new))
    return t.with_columns(out)


def fused(t: pl.DataFrame, other: str, weight: float, ranks: Sequence[str], group: Sequence[str] = GROUP) -> pl.DataFrame:
    names = [f"__fused_{c}" for c in ranks]
    scored = t.with_columns((z(c, group) + weight * z(other, group)).alias(n) for c, n in zip(ranks, names, strict=True))
    return reordered(scored, ranks, names, group).drop(names)
