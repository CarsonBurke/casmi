"""Inputs of the realistic (label-free) joint read on bench v3 np C2.

Every np-ex query with a clean refit score (C2 from bench's matched-inverse run, C1/C3 from `neighbour_scores.py`)
gets its candidates z-scored within its truth-formula roster (xe_mean). Writes, under --out:

- scored.parquet: (qid, ordinal, smiles, is_true, cat, z) for every scored np-ex row;
- targets.parquet: the np C2 rows the joint term may move: each query's top --top rows by z over all rows, plus its
  top --top over known-only rows (catalogued or truth; the bench's known-only scope), flagged by scope;
- structures.parquet: (qid, slot, smiles, z, source, scope, neighbour_cls): the messages each np-ex query sends as a
  neighbour: its top --k candidates by the inverse and by the inverse + prior stack, over all rows and over catalogued
  rows, and its true structure (oracle and C1-library arms only).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from oracle import CHANNELS, DATA, REFIT
from realistic import catalogue_prior

C1C3 = DATA / "tmp/joint_20261121/refit"
STACK_PRIOR = 0.3


def scored() -> pl.DataFrame:
    parts = []
    for roster, scores in ((REFIT / "np-roster.parquet", REFIT / "np/score-0000/inverse.parquet"),
                           (C1C3 / "roster.parquet", C1C3 / "score-0000/inverse.parquet")):
        r = pl.read_parquet(roster, columns=["ordinal", "qid", "ik14", "smiles", "is_true", "cat"])
        s = pl.read_parquet(scores, columns=["qid", "ik14", *CHANNELS])
        assert s.select("qid", "ik14").equals(r.select("qid", "ik14"))
        parts.append(r.hstack(s.select("xe_mean")))
    t = pl.concat(parts)
    assert t.select("qid", "ordinal").is_unique().all()
    t = t.with_columns(z=((pl.col("xe_mean") - pl.col("xe_mean").mean().over("qid"))
                          / pl.col("xe_mean").std().over("qid")).cast(pl.Float32)).drop("xe_mean", "ik14")
    assert t["z"].is_finite().all(), "a neighbour score is missing or a roster has one row"
    return t


def top(frame: pl.DataFrame, n: int) -> pl.DataFrame:
    return frame.sort("z", descending=True).group_by("qid", maintain_order=True).head(n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top", type=int, default=2000)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t = scored()
    t.write_parquet(args.out / "scored.parquet")
    c2 = pl.read_parquet(REFIT / "np-roster.parquet", columns=["qid"]).unique()
    tc2 = t.join(c2, on="qid", how="semi")
    # Targets: the bench's known-only scope (catalogued or truth; every C2 truth is catalogued, so no label enters).
    # Each row is flagged by the scope whose top --top it is in; a scope's joint term moves only its own flagged rows.
    in_all = top(tc2, args.top).select("qid", "ordinal", in_all=pl.lit(True))
    in_known = top(tc2.filter(pl.col("cat") | pl.col("is_true")), args.top).select("qid", "ordinal", in_known=pl.lit(True))
    targets = (tc2.join(in_all, on=["qid", "ordinal"], how="left").join(in_known, on=["qid", "ordinal"], how="left")
               .filter(pl.col("in_all").is_not_null() | pl.col("in_known").is_not_null())
               .with_columns(pl.col("in_all", "in_known").fill_null(False)).sort("qid", "ordinal"))
    targets.select("ordinal", "qid", "smiles", "in_all", "in_known").write_parquet(args.out / "targets.parquet")
    # Messages, one row per (neighbour qid, slot), tagged by source and scope:
    # - inverse: the neighbour's top --k by its clean inverse z;
    # - stack: its top --k by z + STACK_PRIOR * z(catalogue prior), label-free (the weight is forensics' np choice on
    #   another row set, not tuned here);
    # - truth: its true structure (oracle; and, for C1 neighbours, the stand-in for a library hit).
    # Known-only messages come from catalogued rows only: a C3 neighbour's truth is uncatalogued, and a test-time
    # known-only candidate set would not hold it.
    t = catalogue_prior(t)
    parts = []
    for scope, rows in (("all", t), ("known", t.filter("cat"))):
        rows = rows.with_columns(zp=((pl.col("prior") - pl.col("prior").mean().over("qid"))
                                     / pl.col("prior").std().over("qid")).fill_nan(0).fill_null(0))
        for source, score in (("inverse", pl.col("z")), ("stack", pl.col("z") + STACK_PRIOR * pl.col("zp"))):
            parts.append(rows.with_columns(score=score).sort("score", descending=True).group_by("qid", maintain_order=True)
                         .head(args.k).select("qid", "smiles", "ordinal", z="score", source=pl.lit(source), scope=pl.lit(scope)))
    ev = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls", "smiles"])
    parts.append(ev.filter(pl.col("pool") == "np").select(
        "qid", "smiles", ordinal=pl.lit(None, pl.UInt32), z=pl.lit(0.0), source=pl.lit("truth"), scope=pl.lit(None, pl.String),
        cls="cls"))
    structures = (pl.concat([p.with_columns(pl.col("qid").cast(pl.Int64), pl.col("z").cast(pl.Float32)) for p in parts],
                            how="diagonal")
                  .join(ev.select(pl.col("qid").cast(pl.Int64), neighbour_cls="cls"), on="qid", how="left")
                  .drop("cls").with_columns(slot=pl.int_range(pl.len()).over("qid").cast(pl.Int16)))
    structures.write_parquet(args.out / "structures.parquet")
    print(f"{t['qid'].n_unique()} scored queries, {len(targets)} target rows over {targets['qid'].n_unique()} C2 "
          f"queries, {len(structures)} neighbour structures")


if __name__ == "__main__":
    main()
