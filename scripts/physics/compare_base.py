"""Add frozen single-scan c2 scores to a completed S2 physics assignment read."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest
from scripts.physics.assignment import CELLS, paired_uncertainty


def compare(assignments, requests, base):
    spine = requests.select("instance", "row", "spectrum_row")
    if spine["instance"].is_duplicated().any() or spine.select("row", "spectrum_row").is_duplicated().any():
        raise ValueError("Frozen request IDs do not uniquely identify physical drawing/scan pairs")
    exact = spine.join(base.select("row", "spectrum_row", "score"), on=["row", "spectrum_row"],
                       how="left", validate="1:1")
    instance = exact["instance"].to_numpy()
    scores = np.full(instance.max() + 1, np.nan)
    scores[instance] = exact["score"].to_numpy()
    quartet = assignments.select(CELLS).to_numpy()
    supported = assignments["physics"].is_not_null().to_numpy()
    eligible = quartet[supported]
    if (eligible < 0).any() or not np.isin(eligible, instance).all():
        raise ValueError("A scored physics assignment is absent from the frozen base request table")
    value = scores[eligible]
    margin = np.full(len(assignments), np.nan)
    margin[supported] = (value[:, 0] - value[:, 1]) + (value[:, 3] - value[:, 2])
    margin[~np.isfinite(margin)] = np.nan
    return assignments.with_columns(base=pl.Series(margin).fill_nan(None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assignment", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        files = [args.assignment, args.requests, args.base]
        result = compare(*(pl.read_parquet(p) for p in files))
        result.write_parquet(args.out / "assignment.parquet")
        paired_uncertainty(result, ["physics", "sham", "base"]).write_csv(
            args.out / "formula_clusters.tsv", separator="\t")
        bindings = {str(p): file_digest(p) for p in files}
    report = {"candidate_assignments": result["physics"].count(), "complete_base_assignments": result["base"].count(),
              "bindings": bindings, "scope": scope.report(), "main": usage.process()}
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
