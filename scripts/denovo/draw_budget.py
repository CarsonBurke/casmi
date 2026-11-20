"""Publish per-target draw budgets from the frozen D1 baseline spelling scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.decoder_law import draws_to_half, miss_log_probability


def budgets(spellings):
    if spellings.select(pl.struct("qid", "spelling_row").is_duplicated().any()).item():
        raise ValueError("A cached spelling path occurs twice")
    targets = (
        spellings.group_by("qid", "pool", "formula", "found")
        .agg(
            known_spellings=pl.len(),
            known_path_probability=(-pl.col("sample").cast(pl.Float64)).exp().sum(),
        )
        .sort("qid")
    )
    if targets["qid"].n_unique() != len(targets):
        raise ValueError("Inconsistent identity metadata within a target's spellings")
    log_miss = miss_log_probability(targets["known_path_probability"].to_numpy())
    draws = draws_to_half(log_miss)
    return targets.with_columns(
        pl.Series("known_path_p512", -np.expm1(512 * log_miss)),
        pl.Series("known_path_draws50", draws).replace(float("inf"), None),
    )


def check_archive(targets, report):
    groups = {"all": targets, **{key[0]: group for key, group in targets.partition_by("pool", as_dict=True).items()}}
    for name, group in groups.items():
        reference = report["cells"][name]
        if len(group) != reference["n"]:
            raise ValueError(f"Population changed for {name}")
        old_misses = group.filter(~pl.col("found"))
        sample = reference["arms"]["sample"]
        np.testing.assert_allclose(group["known_path_p512"].mean(), sample["known_path_p512"])
        np.testing.assert_allclose(old_misses["known_path_p512"].mean(), sample["known_path_p512_on_old_misses"])
        np.testing.assert_allclose(old_misses["known_path_draws50"].median(), sample["median_draws50_on_old_misses"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", type=Path, required=True)
    args = parser.parse_args()
    source = args.area / "spelling_scores.parquet"
    with Scope(0.05, whole=True) as scope:
        spellings = pl.read_parquet(source, columns=["qid", "pool", "formula", "found", "spelling_row", "sample"])
        targets = budgets(spellings)
        check_archive(targets, json.loads((args.area / "decoder_law.json").read_text()))
        targets.write_parquet(args.area / "draw_budget.parquet")
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"source_sha256": digest, "queries": len(targets), "known_paths": len(spellings),
               "finite_budgets": targets["known_path_draws50"].count(),
               "draws50_quantiles": {
                   str(q): targets["known_path_draws50"].quantile(q) for q in (.1, .5, .9)
               },
               "scope": scope.report(), "process": process(), "gpu_s": 0}
    (args.area / "draw_budget.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
