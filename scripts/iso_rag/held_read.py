"""Read one signed Stage 3 held lane and fit absence calibration on its own lane."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from casmi import receipt
from casmi.metric import grouped_rr
from scripts.iso_rag.c1_census import checked, output, read

IDENTITY = ["bag_id", "qid", "ik14"]
CAL_FOLDS = 5
CAL_RIDGE = .001


def bag_read(bags: pl.DataFrame, candidates: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    scores = scores.select(*IDENTITY, "score", "z_absent", "p_absent")
    if not scores.select(IDENTITY).sort(IDENTITY).equals(candidates.select(IDENTITY).sort(IDENTITY)):
        raise ValueError("score rows do not equal this held lane's frozen candidates")
    rows = candidates.join(scores, on=IDENTITY, how="left", validate="1:1").sort("bag_id", "rank")
    live = rows["score"].is_finite().fill_null(False)
    if not live.equals(rows["ok"].fill_null(False), check_names=False):
        raise ValueError("score coverage differs from the signed native candidate coverage")
    if rows.is_empty():
        raise ValueError("held lane has no candidate scores")
    starts = np.flatnonzero(np.r_[True, np.diff(rows["bag_id"].to_numpy()) != 0])
    true = rows["is_true"].to_numpy()
    values = rows["score"].to_numpy()
    rr = np.nan_to_num(grouped_rr(starts, true, values, keys=rows["key"].to_numpy()), nan=0)
    records = []
    for lo, hi, reciprocal in zip(starts, np.r_[starts[1:], len(rows)], rr, strict=True):
        use = live[lo:hi].to_numpy()
        bid = rows["bag_id"][int(lo)]
        if not use.any():
            records.append((bid, None, None, float(reciprocal)))
            continue
        za = rows["z_absent"][lo:hi].to_numpy()[use]
        p = rows["p_absent"][lo:hi].to_numpy()[use]
        if not np.isfinite(za).all() or not np.isfinite(p).all() or (za != za[0]).any() or (p != p[0]).any():
            raise ValueError(f"bag {bid} lacks one finite absence readout")
        part = values[lo:hi][use]
        norm = logsumexp(part)
        logit = za[0] - norm
        if not np.isclose(p[0], expit(logit), rtol=1e-6, atol=1e-8):
            raise ValueError(f"bag {bid} absence probability disagrees with its unchunked logits")
        truth_score = part[true[lo:hi][use]]
        conditional_loss = norm - logsumexp(truth_score) if len(truth_score) else None
        records.append((bid, float(logit), conditional_loss, float(reciprocal)))
    reads = pl.DataFrame(records, schema={"bag_id": bags.schema["bag_id"], "absence_logit": pl.Float64,
                                         "conditional_loss": pl.Float64, "rank_rr": pl.Float64}, orient="row")
    return bags.join(reads, on="bag_id", how="left", validate="1:1").with_columns(
        pl.col("rank_rr").fill_null(0), absent=~pl.col("bag_has_truth"),
    )


def absence_fit(logits, target):
    def objective(theta):
        x = theta[0] * logits + theta[1]
        error = expit(x) - target
        offset = theta - [1., 0.]
        return (np.mean(np.logaddexp(0, x) - target * x) + CAL_RIDGE * (offset @ offset),
                np.array([np.mean(error * logits), np.mean(error)]) + 2 * CAL_RIDGE * offset)

    fit = minimize(objective, [1., 0.], jac=True, bounds=[(0., None), (None, None)], method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"absence calibration did not converge: {fit.message}")
    return fit.x


def quality(x, target) -> dict:
    p = expit(x)
    bucket = np.minimum((10 * p).astype(np.int64), 9)
    gap = np.bincount(bucket, weights=p - target, minlength=10)
    return {"nll": float(np.mean(np.logaddexp(0, x) - target * x)),
            "brier": float(np.mean((p - target) ** 2)), "ece10": float(np.abs(gap).sum() / len(p))}


def lane_result(rows, lane):
    paired = rows.filter("paired_eligible").sort("qid", "absent")
    if (paired.is_empty() or paired["absence_logit"].null_count()
            or paired.filter(~pl.col("absent"))["conditional_loss"].null_count()
            or paired.group_by("qid").agg(pl.len().alias("bags"), pl.col("absent").n_unique().alias("labels"))
            .filter((pl.col("bags") != 2) | (pl.col("labels") != 2)).height):
        raise ValueError("complete native present/absent pairs are required for the paired benchmark")
    x, target = paired["absence_logit"].to_numpy(), paired["absent"].to_numpy()
    conditional = paired["conditional_loss"].fill_null(0).mean()
    native = quality(x, target)
    result = {"denominator_owners": rows["qid"].n_unique(), "paired_owners": paired["qid"].n_unique(),
              "present_mrr25": rows.filter(~pl.col("absent"))["rank_rr"].mean(),
              "native_absence": native, "native_joint_nll": native["nll"] + conditional}
    if lane == "calibration":
        groups = paired["component"].to_numpy()
        distinct = np.unique(groups)
        if len(distinct) < CAL_FOLDS:
            raise ValueError("not enough distinct formula/copy components for cross-fitted calibration")
        folds = np.searchsorted(distinct, groups) % CAL_FOLDS
        out = np.empty_like(x)
        for index in range(CAL_FOLDS):
            held = folds == index
            slope, bias = absence_fit(x[~held], target[~held])
            out[held] = slope * x[held] + bias
        slope, bias = absence_fit(x, target)
        result.update(cross_fitted_absence=quality(out, target), folds=CAL_FOLDS,
                      calibrator={"slope": float(slope), "bias": float(bias), "ridge": CAL_RIDGE})
    return result


def held_read(native: Path, scores: Path, lane: str, selection_result: Path | None) -> dict:
    native_path = native / "manifest.json"
    meta = read(native_path)
    native_digest = receipt.file_digest(native_path)
    files = {name: output(native, meta, name) for name in ("bags.parquet", "lists_s3.parquet", "coverage.parquet")}
    count = read(native / "count.json")
    if count["manifest"] != native_digest:
        raise ValueError("edge counts address another held native geometry")
    checked(native / "edges.npz", count["output"])
    score_receipt_path = scores.with_suffix(".receipt.json")
    score_receipt = read(score_receipt_path)
    checked(scores, score_receipt["output"])
    proof = score_receipt["inputs"]
    if (score_receipt["config"]["bag_lane"] != lane or proof["bags"] != meta["outputs"]["bags.parquet"]
            or proof["candidates"] != meta["outputs"]["lists_s3.parquet"]
            or proof["default/edges"] != count["output"]):
        raise ValueError("native score receipt does not bind this held lane")
    protocol = {key: value for key, value in score_receipt["config"].items() if key != "bag_lane"}
    if lane == "calibration":
        if selection_result is None:
            raise ValueError("calibration requires the chosen checkpoint's selection read")
        picked = read(selection_result)
        if (picked["lane"] != "selection" or picked["native"] != native_digest
                or picked["scorer"] != proof or picked["protocol"] != protocol):
            raise ValueError("calibration checkpoint, features or policy differ from the selection read")
    bags = pl.read_parquet(files["bags.parquet"]).filter(lane=lane).join(
        pl.read_parquet(files["coverage.parquet"], columns=["bag_id", "paired_eligible"]),
        on="bag_id", how="left", validate="1:1",
    )
    if bags["paired_eligible"].null_count():
        raise ValueError("held geometry coverage is missing signed bags")
    candidates = pl.read_parquet(files["lists_s3.parquet"]).join(bags.select("bag_id"), on="bag_id", how="semi")
    return {"format": "iso-rag-held-read-v1", "lane": lane, "native": native_digest, "scorer": proof,
            "protocol": protocol, "selection": receipt.file_digest(selection_result) if selection_result else None,
            "scores": receipt.file_digest(score_receipt_path),
            "measurements": lane_result(bag_read(bags, candidates, pl.read_parquet(scores)), lane),
            "source": receipt.source_digests()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--lane", choices=("selection", "calibration"), required=True)
    parser.add_argument("--selection-result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt.write(args.out, held_read(args.native, args.scores, args.lane, args.selection_result))


if __name__ == "__main__":
    main()
