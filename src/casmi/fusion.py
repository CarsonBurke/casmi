"""A ranking's groups reordered by a second score while every group keeps its places in the ranking.

A likelihood p(structure | spectra, formula) orders the candidates of one formula and says nothing across formulas.
So a ranking that already orders the formulas takes such a score group by group: the (query, formula) group's rank
values stay where they are in the query's order and are handed to its rows again in the new score's order
(`reordered`). `fused` is the reordering by the ranking's own score plus a weighted second one, each standardised
within its group (`z`), which is how the writer's likelihood enters W1's served ranking (`casmi.aligned.serve`,
ABLATIONS.md 2026-11-17); the evaluation's same-formula reordering (`casmi.omni.evaluate.within_formula`) is the
same `reordered`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

GROUP = ("qid", "formula")


def last(score: str) -> pl.Expr:
    """`score` with its missing values below every present one of the table (and tied with one another)."""
    low = pl.col(score).min()
    return pl.col(score).fill_null(low - low.abs() - 1).fill_null(0.0)


def z(score: str, group: Sequence[str] = GROUP) -> pl.Expr:
    """`score` standardised within its group (sample deviation; a group of one row or of equal values is 0). A row
    without the score sits at its group's mean of the rows that have one: 0."""
    x = pl.col(score)
    return ((x - x.mean().over(group)) / x.std().over(group).fill_null(0).replace(0, 1)).fill_null(0)


def reordered(t: pl.DataFrame, ranks: Sequence[str], scores: Sequence[str], group: Sequence[str] = GROUP) -> pl.DataFrame:
    """`t` (the `group` columns, `ranks`, `scores`) with each group that has a scored row reordered: each of `ranks`
    by its own of `scores`, the group's values of it, sorted, going to its rows in the score's order (unscored rows
    last, tied); a run of rows tied on the score takes the mean of its values, so it stays tied. Groups without a
    scored row are unchanged."""
    group = list(group)
    groups = t.select(group).unique(maintain_order=True).with_row_index("gid")
    # A missing key is a value of its own: unmatched, its rows would share one group across the whole table.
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
        sorted_v = v[rows[np.lexsort((-v[rows], g))]]  # group by group, as `by_score`
        first = np.flatnonzero(start)
        lo, hi = np.minimum.reduceat(sorted_v, first), np.maximum.reduceat(sorted_v, first)
        # A run of equal values keeps its value exactly: a mean's rounding would split it from equal values elsewhere.
        mean = np.where(lo == hi, lo, np.add.reduceat(sorted_v, first) / np.diff(np.r_[first, len(sorted_v)]))
        new = v.copy()
        new[by_score] = mean[block]
        out.append(pl.Series(c, new))
    return t.with_columns(out)


def fused(t: pl.DataFrame, other: str, weight: float, ranks: Sequence[str], group: Sequence[str] = GROUP) -> pl.DataFrame:
    """`t` (the `group` columns, `ranks`, `other`) with each group reordered, each of `ranks` by z(itself) + `weight`
    x z(`other`) (`z`, `reordered`). A row without `other` counts as its group's mean, and a group none of whose rows
    has it keeps its order: there z(`other`) is 0 throughout."""
    names = [f"__fused_{c}" for c in ranks]
    scored = t.with_columns((z(c, group) + weight * z(other, group)).alias(n) for c, n in zip(ranks, names, strict=True))
    return reordered(scored, ranks, names, group).drop(names)
