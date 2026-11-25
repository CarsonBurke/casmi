"""Compare label-blind multi-reader nomination on the current, physical W1 roster."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.cache import write_durable
from casmi.receipt import file_digest, receipt
from casmi.setrank_features import MAX_CANDIDATES
from casmi.setrank_nomination import RRF_OFFSET, nominate_many
from scripts.setrank.current_w1 import BASELINE_LIMIT, ID, QUERY_META, ROWS, current_rows

CHANNELS = ("score", "joint_mean", "anb_wmean", "lib_sim_max")
ARCHIVES = {
    "joint": ("tmp/inverse2_20261121/s1stage2/components/s1-p.parquet", ("joint_mean",)),
    "analog": ("tmp/omnifull_20261120/anb_mk.parquet", ("anb_wmean",)),
    "library_and_forward": ("tmp/omnifull_20261120/readout/cands_base.parquet", ("lib_sim_max", "fwd_ll")),
}
KEYS = ["qid", "mkey"]


def kin2_prefix(rows: pl.DataFrame, limit: int) -> pl.DataFrame:
    return (rows.sort(["qid", "score", "ik14"], descending=[False, True, False])
            .unique(KEYS, keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True).head(limit))


def prefix(rows: pl.DataFrame, size: int) -> pl.DataFrame:
    return rows.group_by("qid", maintain_order=True).head(size)


def hit_rows(queries: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    return candidates.select(KEYS).join(
        queries.select("qid", pl.col("metric_key").alias("mkey")), on=KEYS, how="semi",
    ).select("qid").unique()


def coverage(queries: pl.DataFrame, pools: dict[str, pl.DataFrame]) -> dict:
    cells = queries.select("qid", "pool", "cls")
    for name, candidates in pools.items():
        hits = hit_rows(queries, candidates).with_columns(pl.lit(True).alias(name))
        cells = cells.join(hits, on="qid", how="left", validate="1:1").with_columns(pl.col(name).fill_null(False))
    metrics = list(pools)
    for cap in (BASELINE_LIMIT, MAX_CANDIDATES):
        base = pl.col(f"kin2_{cap}")
        union = pl.col(f"union_{cap}")
        cells = cells.with_columns((union & ~base).alias(f"new_{cap}"), (base & ~union).alias(f"lost_{cap}"))
        metrics.extend((f"new_{cap}", f"lost_{cap}"))
    dropped = pl.col("full") & ~pl.col(f"kin2_{BASELINE_LIMIT}")
    cells = cells.with_columns(
        dropped.alias("base_dropped"),
        (dropped & ~pl.col("truth_formula_kin2_64")).alias("base_still_dropped_on_truth_formula"),
    )
    metrics.extend(("base_dropped", "base_still_dropped_on_truth_formula"))
    agg = (pl.len().alias("queries"), *[pl.col(name).sum() for name in metrics])
    return {"all": cells.select(*agg).row(0, named=True),
            "cells": cells.group_by("pool", "cls").agg(*agg).sort("pool", "cls").to_dicts()}


def compare(data: Path, baseline: Path) -> tuple[pl.DataFrame, dict]:
    queries, rows, inputs, _ = current_rows(data)
    physical = pl.read_parquet(data / ROWS, columns=ID)
    for name, (path, channels) in ARCHIVES.items():
        source = data / path
        cached = pl.read_parquet(source, columns=[*ID, *channels])
        if not cached.select(ID).equals(physical):
            raise ValueError(f"{name} does not bind to the W1 physical row order")
        rows = rows.join(cached, on=ID, how="left", validate="1:1")
        inputs[name] = source
    # Zero library and analog similarities are no-match sentinels.
    rows = rows.with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in ("anb_wmean", "lib_sim_max"))

    kin2_128 = kin2_prefix(rows, MAX_CANDIDATES)
    kin2_64 = prefix(kin2_128, BASELINE_LIMIT)
    known = pl.read_parquet(baseline, columns=[*ID, "mkey"])
    if not known.equals(kin2_64.select(*ID, "mkey")):
        raise ValueError("the Kin2 control does not reproduce the frozen current slate")
    arms = nominate_many(rows, {"union": CHANNELS, "with_forward": (*CHANNELS, "fwd_ll")})
    union, fwd = arms["union"], arms["with_forward"]

    # The known-formula counterfactual belongs only to the diagnostic.
    formulas = pl.read_parquet(data / QUERY_META, columns=["qid", "truth_formula"])
    truth_formula = rows.join(formulas.rename({"truth_formula": "formula"}), on=["qid", "formula"], how="semi")
    pools = {
        "full": rows,
        "kin2_64": kin2_64, "kin2_128": kin2_128,
        "union_64": prefix(union, BASELINE_LIMIT), "union_128": union,
        "union_fwd_64": prefix(fwd, BASELINE_LIMIT), "union_fwd_128": fwd,
        "truth_formula_kin2_64": kin2_prefix(truth_formula, BASELINE_LIMIT),
    }
    result = coverage(queries, pools)
    result["qualification"] = "archived spectral nomination diagnostic"
    result["finite_rows"] = {c: rows[c].is_finite().sum() for c in (*CHANNELS, "fwd_ll")}
    result["rows"] = union.height
    result["formula_units_spanning_packed_sources"] = (union.group_by("qid", "formula")
        .agg(pl.col("source").n_unique().alias("n")).filter(pl.col("n") > 1).height)
    result["binding"] = receipt(inputs | {"frozen_kin2_64": baseline}, {
        "channels": CHANNELS, "optional": "fwd_ll", "limits": [BASELINE_LIMIT, MAX_CANDIDATES],
        "order": ["minimum rank", "reciprocal rank fusion", "metric_key"], "rrf_offset": RRF_OFFSET,
        "ties": "maximum rank within a tied block",
    })
    # IsoFormer's proposal loader orders by score. Publish the union's rank
    # in that field so a later cap preserves the intended nominee order.
    proposal = (union.drop("joint_mean", "anb_wmean", "lib_sim_max", "fwd_ll")
                .rename({"score": "kin2"}).with_columns(score=-pl.col("nomination_rank").cast(pl.Float32)))
    return proposal, result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with usage.Scope() as scope:
        nominees, report = compare(args.data, args.baseline)
        output = args.out / "w1-union-top128-diagnostic.parquet"
        temp = output.with_suffix(".tmp")
        nominees.write_parquet(temp)
        temp.replace(output)
    report["usage"] = scope.report()
    report["slate"] = file_digest(output)
    write_durable(json.dumps(report, indent=2) + "\n", args.out / "w1-union.json")
    print(json.dumps({key: value for key, value in report.items() if key != "binding"}), flush=True)


if __name__ == "__main__":
    main()
