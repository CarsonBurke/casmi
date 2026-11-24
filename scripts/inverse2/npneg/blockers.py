"""Read each inverse on the fixed plain-W1 same-formula blockers by rival source."""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.metric import place_expr
from composition import CATEGORIES, DATA, flags
from evaluate import RUNS, S1, write_json


def read(out: Path) -> list[dict]:
    directory = DATA / "eval_lists/v1"
    physical = (pl.scan_parquet(directory / "rows.parquet").filter(pl.col("source") == "listed")
                .select("qid", "ik14", "metric_key", "formula", "is_true", "w1_score", "w1_raw_rank",
                        "in_library", "in_coconut", "in_lotus", "in_pubchem", "generated", "guided"))
    first = (physical.sort("w1_raw_rank").unique(["qid", "metric_key"], keep="first")
             .with_columns(flags()).collect())
    truths = (first.filter("is_true")
              .select("qid", target_formula="formula", target_score="w1_score", target_np="np_inclusive"))
    q = pl.read_parquet(directory / "queries.parquet", columns=["qid", "pool"])
    blockers = (
        first.filter(~pl.col("is_true")).join(truths, on="qid", validate="m:1")
        .filter((pl.col("formula") == pl.col("target_formula")) & (pl.col("w1_score") > pl.col("target_score")))
        .join(q, on="qid", validate="m:1").filter(pl.col("pool").is_in(["np", "pub"]))
        .select("qid", "metric_key", "pool", "target_np", kind=pl.coalesce(
            [pl.when(pl.col(kind)).then(pl.lit(kind)) for kind in CATEGORIES[:-1]]))
    )
    keys = ["qid", "metric_key"]
    needed = pl.concat([blockers.select(keys).with_columns(is_true=pl.lit(False)),
                        first.filter("is_true").select(*keys, "is_true")])
    original = physical.select(*keys, "ik14").join(needed.lazy(), on=keys, validate="m:1").collect()
    for name in RUNS:
        path = S1 / "s1stage2/scores/s1-p.parquet" if name == "s1-p" else out / name / "w1.parquet"
        source = "joint_mean_own" if name == "s1-p" else "joint_mean"
        score = pl.scan_parquet(path).select("qid", "ik14", pl.col(source).alias(name))
        original = original.lazy().join(score, on=["qid", "ik14"], how="left", validate="m:1").collect()
        if not original[name].is_finite().fill_null(False).all():
            raise ValueError(f"{name} missing a physical blocker or truth score")
    scores = original.group_by(*keys, "is_true").agg(pl.col(*RUNS).max())
    truth_scores = scores.filter("is_true").select("qid", *(pl.col(n).alias(f"{n}_true") for n in RUNS))
    compared = (blockers.join(scores.drop("is_true"), on=keys, validate="1:1")
                .join(truth_scores, on="qid", validate="m:1"))
    # Weight each query equally inside a rival class. Count ties as half an outrank.
    heads = []
    for name in RUNS:
        above, tied = place_expr(pl.col(name), pl.col(f"{name}_true"))
        heads.append((above.cast(pl.Float32) + .5 * tied.cast(pl.Float32)).alias(name))
    return (compared.with_columns(heads).group_by("pool", "target_np", "kind", "qid")
            .agg(pl.len().alias("pairs"), pl.col(*RUNS).mean())
            .group_by("pool", "target_np", "kind").agg(pl.len().alias("queries"), pl.col("pairs").sum(),
                                                     pl.col(*RUNS).mean())
            .sort("pool", "target_np", "kind").to_dicts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = read(args.out)
    write_json(args.out / "blockers.json", {"joint_mean_outrank_fraction": result})
