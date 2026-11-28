"""Measure candidate-vs-query score variation in the sealed pass-11 replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.metric import expected_rr, place
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import _family_grid

PANELS = ("w1", "np500-table", "np500-k128", "h1-k128")
CHECKPOINT = "1c3f1f400f81d4f4216340427ea92b796194b3c7429dc2e3bdd4e36aecf5bb73"
SCORES = ("physics", "forward_v4")


def summary(rows, score, *, normalize):
    unit = pl.col(score) / pl.col("scan_count") if normalize else pl.col(score)
    groups = rows.with_columns(value=unit).group_by("bag_id", maintain_order=True).agg(
        pl.col("truth_formula").first(),
        pl.col("value").mean().alias("mean"),
        pl.col("value").var(ddof=0).alias("variance"),
        pl.col("value").filter(pl.col("is_true")).first().alias("truth"),
        pl.col("value").filter(~pl.col("is_true")).alias("decoys"),
        pl.col(score).filter(pl.col("is_true")).first().alias("raw_truth"),
        pl.col(score).filter(~pl.col("is_true")).alias("raw_decoys"),
    ).filter(pl.col("truth").is_not_null() & (pl.col("decoys").list.len() > 0))
    truth = groups["truth"].to_numpy()
    decoys = groups["decoys"].to_list()
    widths = np.array([len(d) for d in decoys])
    deltas = [t - np.asarray(d) for t, d in zip(truth, decoys, strict=True)]
    ranks = [place(np.asarray(d), t)
             for t, d in zip(groups["raw_truth"], groups["raw_decoys"].to_list(), strict=True)]
    better = np.array([above.sum() for above, _ in ranks])
    tied = np.array([equal.sum() for _, equal in ranks])
    gaps = np.array([[d.mean(), d.min()] for d in deltas])
    rr = expected_rr(better, tied)
    chance = expected_rr(np.zeros_like(widths), widths)
    measures = np.column_stack([gaps, 1 - (better + .5 * tied) / widths, rr, rr - chance])
    names = ("truth_minus_mean_decoy", "truth_minus_best_decoy", "truth_beats_decoy",
             "mrr25", "mrr25_minus_random")
    family = groups["truth_formula"].rank("dense").to_numpy().astype(np.int64) - 1
    point, draws = _family_grid(measures, family, [(np.arange(len(groups)), np.ones(len(groups)), 1.)],
                                int(family.max()) + 1, 5000)
    ci = np.quantile(draws, [.025, .975], axis=0).T
    within = groups["variance"].mean()
    between = groups["mean"].var(ddof=0)
    return {
        "bags": len(groups), "formulas": int(family.max()) + 1, "median_decoys": float(np.median(widths)),
        "within_variance": within, "between_variance": between,
        "within_over_between": within / between if between else None,
        "median_within_sd": float(np.median(np.sqrt(groups["variance"].to_numpy()))),
        "median_truth_minus_mean_decoy": float(np.median(gaps[:, 0])),
        "median_truth_minus_best_decoy": float(np.median(gaps[:, 1])),
        "random_mrr25": float(chance.mean()),
        **{name: {"estimate": float(value), "ci95": interval.tolist()}
           for name, value, interval in zip(names, point, ci, strict=True)},
    }


def read(root, checkpoint=CHECKPOINT):
    manifest = check_unsealed(root / "report.json")
    release = json.loads(manifest.read_text())
    if (release["format"] != "casmi-specworld-physics-v6-held"
            or release["checkpoint"]["sha256"] != checkpoint):
        raise ValueError("the diagnostic requires the requested sealed replay")
    outputs = {}
    for panel in PANELS:
        candidate, query = (require_digest(check_unsealed(root / name), release["outputs"][name])
                            for name in (f"{panel}.parquet", f"{panel}-rr.parquet"))
        queries = pl.scan_parquet(query)
        if panel == "w1":
            queries = queries.filter("disjoint_1713")
        rows = (
            pl.scan_parquet(candidate)
            .select("bag_id", "key", "formula", "is_true", "scan_count", *SCORES)
            .join(queries.select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
            .filter(pl.col("formula") == pl.col("truth_formula"))
            .group_by("bag_id", "key")
            .agg(pl.col("truth_formula").first(), pl.col("is_true").any(),
                 pl.col("scan_count").first(), *(pl.col(score).max() for score in SCORES))
            .sort("bag_id", "key")
            .collect()
        )
        if rows.is_empty() or (rows["scan_count"] < 1).any() or not all(rows[c].is_finite().all() for c in SCORES):
            raise ValueError(f"{panel} has no finite same-formula replay scores")
        outputs[panel] = {score: {name: summary(rows, score, normalize=norm)
                                  for name, norm in (("bag_sum", False), ("per_scan", True))}
                          for score in SCORES}
    return {"parent_report": receipt.file_digest(manifest), "checkpoint": release["checkpoint"],
            "source": receipt.file_digest(Path(__file__)), "panels": outputs}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--checkpoint", type=str, default=CHECKPOINT)
    args = cli.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, read(check_unsealed(args.replay), args.checkpoint))


if __name__ == "__main__":
    main()
