"""Compare the highest-scoring same-formula rivals on the sealed W1 disjoint lane."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.metric import place, place_expr
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import _family_grid
from scripts.specworld.lattice_structure_spread import CHECKPOINT

V7 = "ae77e2ce5e71dd3f764ce2b37f81d1d3e0675b0780930015a1d535b2ae91ad42"
KEY = ("bag_id", "key", "truth_formula", "is_true", "scan_count")


def read(root, endpoint):
    path = check_unsealed(root / "report.json")
    seal = json.loads(path.read_text())
    if seal["format"] != "casmi-specworld-physics-v6-held" or seal["checkpoint"]["sha256"] != endpoint:
        raise ValueError("unexpected held score release")
    rows, queries = (require_digest(check_unsealed(root / name), seal["outputs"][name])
                     for name in ("w1.parquet", "w1-rr.parquet"))
    roster = pl.scan_parquet(queries).filter("disjoint_1713").select("bag_id", "truth_formula")
    if roster.select(pl.len()).collect().item() != 1713:
        raise ValueError("W1 disjoint roster changed")
    values = (pl.scan_parquet(rows).select("bag_id", "key", "formula", "is_true", "scan_count", "physics", "forward_v4")
              .join(roster, on="bag_id", validate="m:1")
              .filter(pl.col("formula") == pl.col("truth_formula"))
              .group_by(KEY).agg(pl.col("physics", "forward_v4").max())
              .filter(pl.col("is_true").any().over("bag_id") & (pl.len().over("bag_id") > 1))
              .sort("bag_id", "key").collect())
    return values, receipt.file_digest(path)


def measure(old, new):
    if not old.select(*KEY, "forward_v4").equals(new.select(*KEY, "forward_v4")):
        raise ValueError("the released scores differ in their W1 drawing scope or control")
    values = new.with_columns(v6=old["physics"]).rename({"physics": "v7", "forward_v4": "v4"})
    truth = values.filter("is_true").select("bag_id", "truth_formula", "scan_count",
                                           **{f"truth_{k}": pl.col(k) for k in ("v6", "v7", "v4")})
    if len(truth) != 1181 or truth["bag_id"].n_unique() != 1181:
        raise ValueError("the audited competitive W1 denominator changed")
    decoys = values.filter(~pl.col("is_true")).drop("truth_formula", "is_true", "scan_count")
    top = {}
    for score in ("v6", "v7", "v4"):
        top[score] = (decoys.sort(["bag_id", score, "key"], descending=[False, True, False])
                      .unique("bag_id", keep="first", maintain_order=True).join(
                          truth, on="bag_id", validate="1:1", maintain_order="left"))
    a = top["v7"]
    worst, _ = place(a["v7"].to_numpy(), a["truth_v7"].to_numpy())
    incumbent_higher, incumbent_tied = place(a["v4"].to_numpy(), a["truth_v4"].to_numpy())
    rejected = ~(incumbent_higher | incumbent_tied)
    incumbent_loses, incumbent_bag_tie = place(top["v4"]["v4"].to_numpy(), a["truth_v4"].to_numpy())
    repeated = a["key"].to_numpy() == top["v6"]["key"].to_numpy()
    above, _ = place_expr(pl.col("v6"), pl.col("v6_at_v7_top"))
    old_rank = (decoys.join(a.select("bag_id", v6_at_v7_top=pl.col("v6")),
                            on="bag_id", validate="m:1").group_by("bag_id").agg(
                                above.sum().alias("v6_above_v7_top")).sort("bag_id"))
    if not old_rank["bag_id"].equals(a["bag_id"]):
        raise ValueError("cross-model rival ordering changed bag identity")
    incumbent_margin = (a["truth_v4"] - a["v4"]).to_numpy() / a["scan_count"].to_numpy()
    measures = np.column_stack((repeated, old_rank["v6_above_v7_top"].to_numpy() < 5, rejected,
                                incumbent_tied, incumbent_loses, ~(incumbent_loses | incumbent_bag_tie),
                                incumbent_margin))[worst]
    formulas = a.filter(pl.Series(worst))["truth_formula"]
    family = formulas.rank("dense").to_numpy().astype(np.int64) - 1
    n = len(formulas)
    point, draws = _family_grid(measures, family, [(np.arange(n), np.ones(n), 1.)], int(family.max()) + 1, 5000)
    endpoints = np.quantile(draws, [.025, .975], axis=0).T
    names = ("same_top_as_v6", "v7_top_among_v6_top5", "v4_rejects_v7_top", "v4_ties_v7_top",
             "v4_also_outranked_in_bag", "v4_strictly_wins_bag", "v4_mean_gap_to_v7_top_per_scan")
    return {"competitive_bags": len(truth), "v7_outranked": n, "families": int(family.max()) + 1,
            "conditional": {name: {"value": float(p), "ci95": interval.tolist()}
                            for name, p, interval in zip(names, point, endpoints, strict=True)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v6", "v7", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    old, s6 = read(check_unsealed(args.v6), CHECKPOINT)
    new, s7 = read(check_unsealed(args.v7), V7)
    report = measure(old, new) | {"v6": s6, "v7": s7, "source": receipt.file_digest(Path(__file__))}
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
