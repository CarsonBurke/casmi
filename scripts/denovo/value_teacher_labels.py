"""Turn exact physical F views into the signed next-action teacher target."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import digest

KEY = ["graph_sid", "spectrum_row"]


def contrast(branches, drawings, scores):
    sums = drawings
    for view in ("own", "donor"):
        sums = sums.join(
            scores.rename({"spectrum_row": view, "ll": f"{view}_ll"}),
            on=["graph_sid", view], how="left", validate="m:1",
        )
    terminated = sums.group_by("bag_id", "metric_key").agg(
        f_own=pl.col("own_ll").sum(),
        f_donor=pl.col("donor_ll").sum(),
        score_pairs=(pl.col("own_ll").is_finite() & pl.col("donor_ll").is_finite()).fill_null(False).sum(),
        expected_pairs=pl.len(),
    ).with_columns(
        interaction=pl.when(pl.col("expected_pairs") == pl.col("score_pairs"))
        .then(pl.col("f_own") - pl.col("f_donor")),
    )
    result = branches
    for role in ("truth", "rival"):
        result = result.join(
            terminated.select("bag_id", pl.col("metric_key").alias(f"{role}_key"),
                              pl.col("interaction").alias(f"{role}_interaction")),
            on=["bag_id", f"{role}_key"], how="left", validate="m:1",
        )
    return result.with_columns(delta_f=pl.col("truth_interaction") - pl.col("rival_interaction")).with_columns(
        target=(pl.col("delta_f").sign() + 1) * .5,
    )


def run(out, scores_path, source_receipt):
    plan = json.loads((out / "teacher_plan.json").read_text())
    receipt = json.loads(source_receipt.read_text())
    if receipt["step"] != 4737 or receipt["requests_sha256"] != plan["outputs"]["requests"]:
        raise ValueError("Incorrect teacher checkpoint or request roster")
    if receipt["scores_sha256"] != digest(scores_path):
        raise ValueError("Teacher score table changed after publication")
    for name in ("draws", "requests"):
        if digest(out / f"teacher_{name}.parquet") != plan["outputs"][name]:
            raise ValueError("Training teacher request binding changed")
    branches_path = out / "branches.parquet"
    if digest(branches_path) != plan["branches_sha256"]:
        raise ValueError("Frozen training branches changed")
    branches = pl.read_parquet(branches_path).filter("fit_eligible")
    requests = pl.read_parquet(out / "teacher_requests.parquet")
    scores = pl.read_parquet(scores_path).select(
        pl.col("graph_sid").cast(pl.UInt64), pl.col("spectrum_row").cast(pl.UInt32), pl.col("ll").cast(pl.Float64),
    )
    if scores.select(KEY).is_duplicated().any() or scores.join(requests, on=KEY, how="anti").height:
        raise ValueError("Teacher scores contain ambiguous or unrequested physical reads")
    result = contrast(branches, pl.read_parquet(out / "teacher_draws.parquet"), scores)
    result.sort("bag_id", "rank").write_parquet(out / "teacher_labels.parquet")
    ready = result.filter(pl.col("target").is_not_null())
    return {"branches": len(result), "labelled_branches": len(ready), "labelled_bags": ready["bag_id"].n_unique(),
            "views_requested": len(requests), "views_finite": scores.filter(pl.col("ll").is_finite()).height,
            "source_receipt_sha256": digest(source_receipt), "labels_sha256": digest(out / "teacher_labels.parquet")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "scores", "receipt"):
        ap.add_argument(f"--{flag}", required=True, type=Path)
    args = ap.parse_args()
    with Scope(.05, whole=True) as scope:
        result = run(args.out, args.scores, args.receipt)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "teacher_labels.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
