"""Check fixed-bag margin directions and archival selection sensitivity."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.crossed_bags_score import interval, probability

READERS = ("f", "a", "masked")


def summarize(scores, metadata):
    own = scores.filter(pl.col("role") == "truth").drop("role", "ik14")
    rivals = scores.filter(pl.col("role") != "truth").join(own, on="qid", validate="m:1", suffix="_true")
    for reader in READERS:
        rivals = rivals.with_columns(
            (pl.col(f"{reader}_own_true") - pl.col(f"{reader}_own")
             - pl.col(f"{reader}_donor_true") + pl.col(f"{reader}_donor")).alias(f"margin_{reader}"),
        )
    payload = {}
    for label in ("all", "top", "random"):
        t = rivals if label == "all" else rivals.filter(pl.col("role") == label)
        qids = t["qid"].unique()
        subset = scores.filter(pl.col("qid").is_in(qids.implode()))
        if label != "all":
            subset = subset.filter(pl.col("role").is_in(["truth", label]))
        q = pl.DataFrame([{"qid": qid, **probability(s, READERS)} for (qid,), s in subset.group_by("qid")])
        q = q.with_columns(pl.col("qid").cast(pl.UInt32)).join(metadata, on="qid", validate="1:1")
        details = {}
        for reader in READERS:
            margin = pl.col(f"margin_{reader}")
            tolerance = pl.col("n_views") * .04 if reader == "f" else pl.lit(.10)
            details[reader] = t.select(
                median_nat=margin.median(),
                positive=pl.when(margin == 0).then(.5).otherwise((margin > 0).cast(pl.Float64)).mean(),
                ambiguity_credit=pl.when(margin.abs() <= tolerance).then(.5)
                .otherwise((margin > 0).cast(pl.Float64)).mean(),
                ambiguous=(margin.abs() <= tolerance).sum(),
            ).row(0, named=True)
        payload[label] = {"queries": len(q), "rivals": len(t), "surplus_95": interval(q), "margin_direction": details,
                          **q.select(pl.col("a_own", "a_donor", "f_own", "f_donor", "surplus").mean()).row(0, named=True)}
    return payload


def read(data, runs, out):
    scores = pl.read_parquet(out / "scores.parquet")
    meta = pl.read_parquet(out / "queries.parquet").select("qid", "formula")
    tc = data / "tmp/frigid_audit_20261119/tc"
    donors = pl.read_parquet(tc / "donors.parquet").select("qid", "donor_key").unique()
    collisions = scores.join(donors, on="qid", validate="m:1").filter(pl.col("ik14") == pl.col("donor_key")).height
    scans = pl.read_parquet(out / "pairs.parquet")
    wanted = pl.concat([scans["own"], scans["donor"]]).unique()
    modes = (
        pl.scan_parquet(data / "corpus/spectra_store/meta.parquet").with_row_index("spec")
        .filter(pl.col("spec").cast(pl.Int64).is_in(wanted.implode()))
        .select(pl.col("spec").cast(pl.Int64), "mode").collect(engine="streaming")
    )
    paired = scans.join(modes, left_on="own", right_on="spec", validate="m:1").join(
        modes, left_on="donor", right_on="spec", validate="m:1", suffix="_donor",
    )
    replays = (tc / "read.json", data / "tmp/basin_20261119/l2/fread/read_0.json",
               *(runs / "one/forward/f0/holdout_bucket").glob("read_*.json"))
    bound = [{"file": str(p), "step": json.loads(p.read_text())["step"]} for p in replays]
    if any(r["step"] != 4737 for r in bound):
        raise ValueError("Archived likelihood checkpoint step mismatch")
    return {"roles": summarize(scores, meta), "donor_rival_collisions": collisions,
            "polarity_mismatches": paired.filter(pl.col("mode") != pl.col("mode_donor")).height, "f_receipts": bound}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "runs", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        result = read(args.data, args.runs, args.out)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / "sensitivity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
