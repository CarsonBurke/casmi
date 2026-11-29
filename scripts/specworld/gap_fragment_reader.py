"""CPU 2x2 for the roster/W1 gap: validation queries on the roster bank versus W1 queries on cut W1 pools.

Inputs are the bank diagnosis (`diagnose_fragment_reader.py`) and the held quarter release that the paired read
uses. W1 pools are cut to roster size by uniform draws of distinct rival keys, so pool size and query set separate.
The pairwise loss rate (fraction of distinct rivals scored above the truth, ties half) is free of bag size.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.metric import grouped_rr
from casmi.specworld.data import check_unsealed
from scripts.specworld import read_fragment_reader as R

NAMES = ("forward_v4", "physics_v5", "reader")
SOURCES = {"all": None, "catalogue": 1, "writer": 2, "edits": 4}
CUTS = (4, 10, 32)
DRAWS = 20


def mrr(t, names, bag, key):
    """Expected MRR over competitive bags (a truth and at least one rival)."""
    rival = t.group_by(bag).agg((~pl.col("is_true")).any().alias("r"), pl.col("is_true").any().alias("h"))
    t = t.join(rival.filter("r", "h").select(bag), on=bag, how="semi").sort(bag, key)
    ids = t[bag].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    truth, keys = t["is_true"].to_numpy(), t[key].to_numpy()
    out = {n: float(np.nanmean(grouped_rr(starts, truth, t[n].to_numpy(), keys))) for n in names}
    out["chance"] = float(np.nanmean(grouped_rr(starts, truth, np.zeros(len(t)), keys)))
    out["bags"] = len(starts)
    return out


def loss_rate(t, names, bag, key):
    out = {}
    for n in names:
        valid = t.filter(pl.col(n).is_not_nan())
        best = valid.filter("is_true").group_by(bag).agg(pl.col(n).max().alias("truth"))
        rivals = valid.filter(~pl.col("is_true")).group_by(bag, key).agg(pl.col(n).max()).join(best, on=bag)
        per_bag = rivals.group_by(bag).agg(
            ((pl.col(n) > pl.col("truth")).mean() + .5 * (pl.col(n) == pl.col("truth")).mean()).alias("e"))
        out[n] = float(per_bag["e"].mean())
    return out


def w1_rows(v5, v6, held):
    """The locked 1,181 competitive truth-formula bags with all three scorers, as the paired read sees them."""
    captured = []
    conditional = R._conditional

    def grab(rows, queries, names):
        captured.append((rows, queries))
        return conditional(rows, queries, names)

    R._conditional = grab
    try:
        R.read(v5, v6, held)
    finally:
        R._conditional = conditional
    rows, queries = captured[0]
    rows = rows.join(queries.select("bag_id", "truth_formula"), on="bag_id").filter(
        pl.col("formula") == pl.col("truth_formula"))
    competitive = rows.group_by("bag_id").agg(
        pl.col("is_true").any().alias("t"), (~pl.col("is_true")).any().alias("r")).filter("t", "r")
    rows = rows.join(competitive.select("bag_id"), on="bag_id", how="semi")
    if rows["bag_id"].n_unique() != 1181:
        raise ValueError("the W1 cut must start from the locked 1,181 bags")
    return rows


def cut(rows, k, seed):
    keys = rows.filter(~pl.col("is_true")).select("bag_id", "key").unique().sort("bag_id", "key")
    keys = keys.with_columns(u=pl.Series(np.random.default_rng(seed).random(len(keys))))
    pick = keys.filter(pl.col("u").rank("ordinal").over("bag_id") <= k)
    return pl.concat([rows.filter("is_true"), rows.filter(~pl.col("is_true")).join(
        pick.select("bag_id", "key"), on=["bag_id", "key"], how="semi")])


def bank(path):
    t = pl.read_parquet(check_unsealed(path)).with_columns(is_true=pl.col("proposal") == -1)
    out = {}
    for name, bit in SOURCES.items():
        part = t if bit is None else t.filter(pl.col("is_true") | ((pl.col("source_flags") & bit) > 0))
        donor = part.filter(pl.col("wrong").is_not_nan())
        out[name] = {
            "right": mrr(part, ["right"], "owner", "proposal"),
            "loss_rate": loss_rate(part, ["right"], "owner", "proposal")["right"],
            "donor_comparable": {**mrr(donor, ["right", "wrong"], "owner", "proposal")},
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--v5", type=Path, required=True)
    parser.add_argument("--v6", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(R.REBIND)))
    diagnosis = json.loads(check_unsealed(args.diagnosis / "result.json").read_text())
    rows = w1_rows(args.v5, args.v6, args.held)
    w1 = {"full": {**mrr(rows, NAMES, "bag_id", "key"), "loss_rate": loss_rate(rows, NAMES, "bag_id", "key"),
                   "rival_keys_mean": float(rows.filter(~pl.col("is_true"))
                                            .group_by("bag_id").agg(pl.col("key").n_unique())["key"].mean())}}
    for k in CUTS:
        draws = [mrr(cut(rows, k, seed), NAMES, "bag_id", "key") for seed in range(DRAWS)]
        w1[f"random_{k}"] = {n: float(np.mean([d[n] for d in draws])) for n in (*NAMES, "chance")}
    report = {
        "diagnosis": receipt.file_digest(args.diagnosis / "result.json"),
        "checkpoint": diagnosis["checkpoint"],
        "bank": {name: bank(args.diagnosis / f"{name}.parquet") for name in diagnosis["panels"]},
        "w1": w1,
    }
    receipt.write(args.out, report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
