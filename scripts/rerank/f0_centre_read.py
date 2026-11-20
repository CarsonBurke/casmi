"""Compare raw and centred f0 using the same occupied W1 slots and physical frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.metric import grouped_rr
from scripts.rerank.f0_centre import MANIFEST, PAIRS, formula_family

KEY = ["qid", "drawing_id"]
LABELS = ["w1", "raw", "centred"]


def slots(listed: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    eligible = (listed.join(features, on=KEY, how="inner", validate="1:1")
                .filter(pl.col("f0_raw").is_finite(), pl.col("f0_centre_views") == 1)
                .with_columns(raw=pl.col("f0_raw"), centred=pl.col("f0_raw") - pl.col("f0_centre")))
    family = ["qid", "formula"]
    pos = (eligible.select(*family, "w1").sort([*family, "w1"], descending=[False, False, True])
           .with_columns(slot=pl.col("w1").cum_count().over(family)).rename({"w1": "position"}))
    for arm in ("raw", "centred"):
        ordering = (eligible.sort([*family, arm, "w1"], descending=[False, False, True, True])
                    .with_columns(slot=pl.col("w1").cum_count().over(family))
                    .join(pos, on=[*family, "slot"], validate="1:1")
                    .select(*KEY, pl.col("position").alias(arm)))
        listed = listed.join(ordering, on=KEY, how="left", validate="1:1").with_columns(
            pl.coalesce(arm, "w1").alias(arm))
    return listed


def uncertainty(q: pl.DataFrame, delta: str) -> list[float]:
    sums = q.group_by("family").agg(
        numerator=(pl.col(delta) * pl.col("weight")).sum(), denominator=pl.col("weight").sum()).sort("family")
    n, d = sums["numerator"].to_numpy(), sums["denominator"].to_numpy()
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(16):
        at = rng.integers(0, len(n), size=(128, len(n)))
        ratio = np.divide(n[at].sum(1), d[at].sum(1), out=np.full(128, np.nan), where=d[at].sum(1) > 0)
        draws.append(ratio)
    return np.nanquantile(np.concatenate(draws), [0.05, 0.95]).tolist()


def read(out: Path, *, features: pl.DataFrame | None = None, result_file: Path | None = None) -> dict:
    f = pl.read_parquet(out / "features.parquet") if features is None else features
    frontier = pl.read_parquet(out / "frontier.parquet")
    eval_q = pl.read_parquet(MANIFEST / "queries.parquet", columns=["qid", "formula", "judge_weight", "pool", "cls"])
    listed = (
        pl.scan_parquet(MANIFEST / "rows.parquet").filter(pl.col("source") == "listed", pl.col("metric_key").is_not_null())
        .select(*KEY, "formula", "metric_key", "is_true", "w1_raw_rank")
        .sort(["qid", "w1_raw_rank", "drawing_id"]).unique(["qid", "metric_key"], maintain_order=True)
        .with_columns(w1=-pl.col("w1_raw_rank").cast(pl.Int32)).collect()
    )
    scored = slots(listed, f.join(frontier, on=KEY, how="semi")).sort(["qid", "w1_raw_rank"])
    qid = scored["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    truth = scored["is_true"].to_numpy()
    keys = scored["metric_key"].to_list()
    rr = pl.DataFrame({"qid": qid[starts], **{
        arm: np.nan_to_num(grouped_rr(starts, truth, scored[arm].to_numpy(), keys)) for arm in LABELS}})
    coverage = (f.join(frontier, on=KEY, how="semi")
                .group_by("qid").agg(frontier_rows=pl.len(),
                                     direct=(pl.col("f0_direct_support") > 0).sum(),
                                     complete=(pl.col("f0_centre_views") == 1).sum()))
    queries = (eval_q.join(rr, on="qid", how="left").join(coverage, on="qid", how="left")
         .with_columns(pl.col(*LABELS, "frontier_rows", "direct", "complete").fill_null(0),
                       family=pl.col("formula").map_elements(formula_family, return_dtype=pl.String))
         .with_columns(gain=pl.col("centred") - pl.col("raw")).sort("qid"))
    queries.write_parquet(result_file if result_file is not None else out / "rr.parquet")
    result = {}
    for label, weight in (("uniform", pl.lit(1.0)), ("judge", pl.col("judge_weight").fill_null(0))):
        q = queries.with_columns(weight=weight)
        rr_values = q.select(*[
            ((pl.col(arm) * pl.col("weight")).sum() / pl.col("weight").sum()).alias(arm) for arm in LABELS
        ]).row(0, named=True)
        result[label] = rr_values | {"centre_minus_raw": rr_values["centred"] - rr_values["raw"],
                                     "cluster90": uncertainty(q, "gain")}
    result["by_pool"] = (queries.group_by("pool").agg(pl.len().alias("queries"), *[pl.col(a).mean() for a in LABELS],
                                                       pl.col("direct", "complete", "frontier_rows").sum())
                         .sort("pool").to_dicts())
    weighted = pl.col("judge_weight").fill_null(0)
    result["by_cell"] = (queries.group_by("pool", "cls")
                        .agg(pl.len().alias("queries"), weighted.sum().alias("weight"),
                             *[pl.col(a).mean().alias(f"{a}_uniform") for a in LABELS],
                             *[pl.when(weighted.sum() > 0).then((pl.col(a) * weighted).sum() / weighted.sum())
                               .alias(f"{a}_judge") for a in LABELS],
                             pl.col("direct", "complete", "frontier_rows").sum())
                        .sort("pool", "cls").to_dicts())
    result["paired_table"] = str(PAIRS)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = read(args.out)
    result["scope"] = scope.report()
    (args.out / "read.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
