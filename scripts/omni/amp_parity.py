"""Whether reads of one network on one candidate table at different precisions agree (`casmi.omni.evaluate score
--read NAME=PATH@PRECISION`): per query over the rows both scored, the top-1 agreement, the within-query Spearman
of the scores and the score differences; per channel (`<name>_channels.parquet`, what stage 2's trees read) the max, 99.9th percentile
and mean signed difference, raw and as each row's gap to its query's best (a systematic offset moves the raw value
and not the gap); with `--w1`, also each read's same-formula RR@25 and their paired difference.

    python scripts/omni/amp_parity.py --out data/e2s/omni/w1 --reference omni-kin2-fp32 --name omni-kin2-bf16 \
        --name omni-kin2-fp16 --w1 --report REPORT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s import evaluate as e2s
from casmi.omni import evaluate as ev


def scores(out: Path, name: str) -> pl.DataFrame:
    return e2s.read_scores(out / "scores" / f"{name}.parquet").select(*ev.KEYS, "score")


def agreement(a: pl.DataFrame, b: pl.DataFrame) -> dict:
    both = a.join(b, on=ev.KEYS, how="full", validate="1:1", suffix="_b", coalesce=True)
    j = both.drop_nulls(["score", "score_b"])
    d = (j["score_b"] - j["score"]).abs().to_numpy()
    per = (j.group_by("qid")
           .agg(n=pl.len(),
                top=pl.col("ik14").sort_by("score", descending=True).first()
                == pl.col("ik14").sort_by("score_b", descending=True).first(),
                rho=pl.corr(pl.col("score").rank(), pl.col("score_b").rank())))
    multi = per.filter(pl.col("n") > 1)
    rho = multi["rho"].fill_nan(1.0).to_numpy()  # a query whose scores tie throughout in both reads
    return {"rows": j.height, "rows_scored_by_one": both.height - j.height - both.filter(pl.col("score").is_null() & pl.col("score_b").is_null()).height, "queries": per.height,
            "top1_agreement": float(per["top"].mean()),
            "spearman": {"mean": float(rho.mean()), "min": float(rho.min()), "p01": float(np.quantile(rho, .01)),
                         "median": float(np.median(rho))},
            "abs_diff": {"max": float(d.max()), "p999": float(np.quantile(d, .999)), "p99": float(np.quantile(d, .99)),
                         "median": float(np.median(d))}}


CHANNELS = ("score", "ll", "r_cell", "r_list", "spec_max", "spec_mean", "spec_min")


def channel_diffs(out: Path, reference: str, name: str) -> dict:
    """Per channel of `CHANNELS` the differences `name` - `reference` over rows both read: raw, and as the gap to
    the query's best row of that channel (the trees' within-query feature); n_spec must agree exactly."""
    read = lambda n: pl.read_parquet(out / "scores" / f"{n}_channels.parquet")  # noqa: E731
    j = read(reference).join(read(name), on=ev.KEYS, how="inner", validate="1:1", suffix="_b").drop_nulls("score")
    result = {"rows": j.height, "n_spec_differs": int((j["n_spec"] != j["n_spec_b"]).sum())}
    for c in CHANNELS:
        gaps = j.select((pl.col(x) - pl.col(x).max().over("qid")).alias(x) for x in (c, f"{c}_b"))
        result[c] = {}
        for kind, frame in (("raw", j), ("gap", gaps)):
            d = (frame[f"{c}_b"] - frame[c]).drop_nulls().to_numpy()
            d = d[np.isfinite(d)]
            a = np.abs(d)
            result[c][kind] = {"max": float(a.max()), "p999": float(np.quantile(a, .999)), "mean": float(d.mean())}
    return result


def w1_rr(out: Path, a: pl.DataFrame, b: pl.DataFrame, rng: np.random.Generator) -> dict:
    t = pl.read_parquet(out / "table.parquet").select(*ev.KEYS, "formula", "is_true", *e2s.REFERENCES["W1"])
    rr = [ev.per_query(e2s.attach(t, s).with_columns(e2s.last("score")), "score").select("qid", "rr") for s in (a, b)]
    j = rr[0].join(rr[1], on="qid", validate="1:1", suffix="_b")
    d = (j["rr_b"] - j["rr"]).to_numpy()
    d = d[np.isfinite(d)]
    boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return {"reference": float(np.nanmean(j["rr"].to_numpy())), "name": float(np.nanmean(j["rr_b"].to_numpy())),
            "diff": float(d.mean()), "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
            "queries_changed": int((np.abs(d) > 1e-9).sum()), "queries": len(d)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="the candidate table's build")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--name", action="append", required=True)
    ap.add_argument("--w1", action="store_true", help="also W1's same-formula RR@25 per read")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    ref = scores(args.out, args.reference)
    rng = np.random.default_rng(0)
    result = {"out": str(args.out), "reference": args.reference, "pairs": {}}
    for name in args.name:
        s = scores(args.out, name)
        r = agreement(ref, s) | {"channels": channel_diffs(args.out, args.reference, name)}
        r |= {"w1_rr": w1_rr(args.out, ref, s, rng)} if args.w1 else {}
        result["pairs"][name] = r
        print(name, json.dumps(r))
    args.report.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
