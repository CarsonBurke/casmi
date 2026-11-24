"""Bind a no-cap likelihood read to frozen blockers and issued rank lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.metric import grouped_rr
from casmi.receipt import file_digest

EVAL = Path("data/eval_lists/v1")
F0 = EVAL / "f0_step4737"
LEDGER = Path("data/tmp/rerank_20261119/listed_placebo/edges.parquet")
SUPPORT = Path("data/tmp/physics_20261119/placebo_support/edges.parquet")
AUDIT = Path("data/tmp/probes_20261120/preprocessing/receipt.json")
META = Path("data/corpus/spectra_store/meta.parquet")
PEAK_OFFSET = META.with_name("peak_off.npy")


def archive_baseline(frame, query):
    rows = frame.sort("qid")
    qid = rows["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    value = grouped_rr(starts, rows["is_true"].to_numpy(), rows["f0_sum"].fill_null(np.nan).to_numpy(),
                       keys=rows["metric_key"].to_numpy())
    rank = query.join(pl.DataFrame({"qid": qid[starts], "rr": value}), on="qid", how="left")
    weight = rank["judge_weight"].fill_null(0).to_numpy()
    rr = rank["rr"].fill_nan(0).fill_null(0).to_numpy()
    return {"rows": rows.height, "queries": rank.height, "finite_scores": int(rows["f0_sum"].is_finite().sum()),
            "rr25": float(rr.mean()), "native_weighted_rr25": float(np.average(rr, weights=weight))}


def inventory(out):
    paths = [LEDGER, SUPPORT, AUDIT, META, PEAK_OFFSET, EVAL / "rows.parquet", EVAL / "queries.parquet", F0 / "binding.json",
             F0 / "view_ll.parquet", F0 / "scores.parquet"]
    inputs = {str(path): file_digest(path) for path in paths}
    audit = json.loads(AUDIT.read_text())
    binding = json.loads((F0 / "binding.json").read_text())
    if inputs[str(LEDGER)] != audit["inputs"][str(LEDGER)] or binding["step"] != 4737:
        raise ValueError("The frozen blocker or checkpoint binding changed")
    if any(inputs[str(F0 / name)] != binding["files"][name] for name in ("scores.parquet", "view_ll.parquet")):
        raise ValueError("The archived likelihood bytes changed")

    cohort = (pl.scan_parquet(SUPPORT).filter(pl.col("ledger") == "W1 listed", pl.col("support_state") == "scored")
              .select("edge_id", "qid", "truth_key", "rival_key", "origin").collect())
    edges = (pl.scan_parquet(LEDGER).filter("same_formula")
             .select("edge_id", "qid", truth_key="truth_metric_key", rival_key="rival_metric_key",
                     truth_sid="truth_issued_sid", rival_sid="rival_issued_sid", scans="spectra",
                     debit="judge_loss", band="band", pool="pool", cls="cls").collect())
    keys = ["edge_id", "qid", "truth_key", "rival_key"]
    edges = cohort.join(edges, on=keys, how="left", validate="1:1")
    if edges.height != 10_749 or edges["scans"].null_count() or not np.isclose(edges["debit"].sum(), .30309708223283593):
        raise ValueError("Failed to reconstruct the integrate2 blocker cohort")

    physical = edges.explode("scans", empty_as_null=False).rename({"scans": "spectrum_row"})
    requests = (pl.concat([physical.select(sid=f"{side}_sid", spectrum_row="spectrum_row") for side in ("truth", "rival")])
                .unique().sort("sid", "spectrum_row")
                .cast({"sid": pl.UInt32, "spectrum_row": pl.UInt32}))
    # Native IDs index the physical store, independent of upstream spec_id labels.
    off = np.load(PEAK_OFFSET, mmap_mode="r")
    meta = pl.DataFrame({"spectrum_row": np.arange(len(off) - 1, dtype=np.uint32), "peaks": np.diff(off)}).lazy()
    archive = pl.scan_parquet(F0 / "view_ll.parquet")
    request = (requests.lazy().join(meta, on="spectrum_row", how="left", validate="m:1")
               .join(archive.select("sid", "spectrum_row", "f0_ll"), on=["sid", "spectrum_row"], how="left",
                     validate="1:1").collect())
    if request["peaks"].null_count():
        raise ValueError("A blocker scan has no native store metadata")
    request.write_parquet(out / "blocker_views.parquet")
    edges.write_parquet(out / "blockers.parquet")

    full_views = (archive.join(meta, on="spectrum_row", how="left", validate="m:1").select(
        views=pl.len(), finite=pl.col("f0_ll").is_finite().sum(), full_peaks=pl.col("peaks").sum(),
        cap128_peaks=pl.col("peaks").clip(upper_bound=128).sum(), over128=(pl.col("peaks") > 128).sum(),
        no_count=pl.col("peaks").null_count(),
    ).collect().row(0, named=True))
    if full_views["no_count"]:
        raise ValueError("Archived view references a missing native scan")
    query = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "judge_weight"])
    rows = (pl.scan_parquet(EVAL / "rows.parquet").filter("is_key_rep")
            .select("qid", "drawing_id", "source", "metric_key", "is_true", "q_drawing_matches_key")
            .join(pl.scan_parquet(F0 / "scores.parquet").select("qid", "drawing_id", "f0_sum"),
                  on=["qid", "drawing_id"], how="left", validate="1:1")
            .with_columns(pl.when(pl.col("q_drawing_matches_key").fill_null(False)).then("f0_sum").alias("f0_sum"))
            .drop("q_drawing_matches_key").collect())
    finite = request.filter(pl.col("f0_ll").is_finite())
    # Complete bags require every physical acquisition for both candidate drawings.
    covered = physical.cast({"truth_sid": pl.UInt32, "rival_sid": pl.UInt32, "spectrum_row": pl.UInt32})
    for side in ("truth", "rival"):
        covered = covered.join(finite.select(pl.col("sid").alias(f"{side}_sid"), "spectrum_row",
                                             pl.col("f0_ll").alias(f"{side}_ll")),
                               on=[f"{side}_sid", "spectrum_row"], how="left", validate="m:1")
    covered = (covered.group_by("edge_id").agg(
        complete=pl.all_horizontal(pl.col("truth_ll", "rival_ll").is_not_null()).all(),
        margin=(pl.col("truth_ll") - pl.col("rival_ll")).sum(),
    ).filter("complete"))
    blocker_scan = request.select("spectrum_row", "peaks").unique()
    return {"inputs": inputs, "step": 4737, "full_views": full_views,
            "blockers": {"edges": edges.height, "queries": edges["qid"].n_unique(), "views": request.height,
                         "archived_views": finite.height, "archived_pairs": covered.height,
                         "archive_truth_win": float(covered.select(((pl.col("margin") > 0).cast(pl.Float64) +
                                                                     .5 * (pl.col("margin") == 0)).mean()).item()),
                         "scans": blocker_scan.height, "over128_scans": int((blocker_scan["peaks"] > 128).sum()),
                         "at512_scans": int((blocker_scan["peaks"] == 512).sum()),
                         "full_peaks": int(request["peaks"].sum()),
                         "cap128_peaks": int(request["peaks"].clip(upper_bound=128).sum())},
            "baseline": {"listed": archive_baseline(rows.filter(pl.col("source") == "listed"), query),
                         "listed_and_written": archive_baseline(rows, query)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = inventory(args.out)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / "scope.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
