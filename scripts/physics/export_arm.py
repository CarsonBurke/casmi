"""Map exact physical candidate-scan scores to c2-rank external arms."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ID = ["qid", "drawing_id"]
PHYSICAL = ["row", "spectrum_row"]


def arm_scores(roster, physical, name):
    """Join every requested view, retaining null if any scan failed or the bag is empty."""
    if roster.select(ID).is_duplicated().any():
        raise ValueError("The roster must have one row per query/drawing")
    score = pl.col("score")
    requests = roster.select(*ID, "row", spectrum_row="spectrum_rows").explode("spectrum_row", empty_as_null=True)
    joined = requests.join(physical.select(*PHYSICAL, score=pl.col(name)), on=PHYSICAL, how="left", validate="m:1")
    result = joined.group_by(ID).agg(
        score=pl.when(score.is_finite().fill_null(False).all()).then(score.mean()),
        requested=pl.col("spectrum_row").count(),
        scored=score.is_finite().fill_null(False).sum(),
    )
    return roster.select(ID).join(result, on=ID, how="left", validate="1:1", maintain_order="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path, help="(qid, drawing_id, row, spectrum_rows) using the physical score store's row basis")
    parser.add_argument("physical", type=Path, help="(row, spectrum_row, physics, sham) on the exact requested acquisitions")
    parser.add_argument("arms", type=Path, help="c2-rank output arms directory")
    args = parser.parse_args()
    roster = pl.read_parquet(args.roster, columns=[*ID, "row", "spectrum_rows"])
    physical = pl.read_parquet(args.physical)
    args.arms.mkdir(parents=True, exist_ok=True)
    for arm in ("physics", "sham"):
        result = arm_scores(roster, physical, arm)
        result.select(*ID, "score").write_parquet(args.arms / f"{arm}.parquet")


if __name__ == "__main__":
    main()
