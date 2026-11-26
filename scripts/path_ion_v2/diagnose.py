"""Localize the signed v1 error before changing the training recipe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.frag_physics.roster import Inputs
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.path_ion_fit.report import SCORE_CHECKPOINT, native_panel

SOURCE = Path("data/tmp/path_ion_fit_20261126")
READS = ("pathion", "pathion_ll", "e2e_v9", "e2e_v9_ll")


def rank_summary(bags, rows):
    ranks = expected_rr(bags, rows, READS)
    return {c: ranks[c].mean() for c in READS}


def pair_summary(rows):
    x = {}
    names = (*READS, "fwd_native_ll", "omni_native_ll")
    for c in names:
        score = rows[c].to_numpy()
        x[c] = (score > 1e-12).astype(float) + .5 * (np.abs(score) <= 1e-12)
    return {
        "n": rows.height,
        "win": {c: float(np.mean(v)) for c, v in x.items()},
        "correction_delta": paired(x["pathion"] - x["pathion_ll"], rows["family_component"].to_numpy()),
        "fwd_win_and_pathion_loss": int(np.count_nonzero((x["fwd_native_ll"] == 1) & (x["pathion"] == 0))),
    }


def run(out: Path, source: Path, report_dir: Path):
    inputs = Inputs()
    scores = json.loads((source / "held-scores/scores.json").read_text())
    report_file = report_dir / "report.json"
    report = json.loads(report_file.read_text())
    with usage.Scope() as scope:
        v9 = receipt.file_digest(inputs.bind(SCORE_CHECKPOINT))
        tape = inputs.bind(source / "held-scores/h1-k128.parquet",
                           json.loads((source / "held-scores/h1-k128.json").read_text())["output"])
        bags, h1 = native_panel(Path("data"), "h1-k128", pl.read_parquet(tape), inputs, v9)
        heavy = bags.filter(pl.col("mass") >= 550)
        h1 = h1.join(heavy.select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
        same = h1.filter(pl.col("formula") == pl.col("truth_formula"))
        heavy_reached = heavy.join(same.filter("is_true").select("bag_id").unique(), on="bag_id", how="semi")
        truths = same.filter("is_true").group_by("bag_id").agg(
            pl.col("pathion").max().alias("truth_pathion"),
            pl.col("pathion_ll").max().alias("truth_ll"),
        )
        rivals = h1.filter(~pl.col("is_true")).group_by("bag_id", "key", "truth_formula", "formula").agg(
            pl.col("pathion").max(), pl.col("pathion_ll").max(),
        ).join(truths, on="bag_id", validate="m:1")
        more = {}
        for c, t in (("pathion", "truth_pathion"), ("pathion_ll", "truth_ll")):
            top = rivals.filter(pl.col(c) > pl.col(t))
            more[c] = {name: group["bag_id"].n_unique() for name, group in
                       (("same_formula", top.filter(pl.col("formula") == pl.col("truth_formula"))),
                        ("other_formula", top.filter(pl.col("formula") != pl.col("truth_formula"))))}
        fixed = pl.read_parquet(inputs.bind(report_dir / "pair_margins.parquet",
                                             report["outputs"]["pair_margins.parquet"]))
        clean = fixed.filter((pl.col("panel") == "w1") & pl.col("fwd_pair_clean"))
        equal = clean.filter("fwd_equal_occupied", "omni_equal_occupied")
        reached_rr = expected_rr(heavy_reached, same, READS)
        outside = {c: (reached_rr[c] == 0).sum() for c in READS}
        result = {
            "heavy": {"n": heavy.height, "reached": heavy_reached.height,
                      "full": rank_summary(heavy, h1), "truth_formula": rank_summary(heavy, same),
                      "reached_formula": rank_summary(heavy_reached, same),
                      "queries_with_higher_false": more, "reached_formula_outside25": outside},
            "w1_clean": pair_summary(clean), "w1_clean_equal_occupancy": pair_summary(equal),
            "w1_clean_equal_occupancy_rescues": pair_summary(equal.filter(physics_case="lgbm_only")),
            "fit_deltas": report["pairs"]["h1_heavy"]["rel_density_delta"],
            "bindings": {"scores_receipt": scores["output"], "inputs": inputs.digests,
                         "report": receipt.file_digest(report_file)},
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, result | {"usage": scope.report()})
    print({k: v for k, v in result.items() if k != "bindings"}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--report-dir", type=Path)
    args = p.parse_args()
    run(args.out, args.source, args.report_dir or args.source / "report-k128-gate")


if __name__ == "__main__":
    main()
