"""Open the frozen F-readable overlap of the completed T-D matched draw test."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import ARMS


def reduce(d4, td):
    universe = pl.read_parquet(d4).select(
        pl.col("qid").cast(pl.Int64), pool_d4="pool", readable=pl.col("f_writer_rr").fill_null(0) > 0,
    )
    if len(universe) != 564 or universe["readable"].sum() != 322:
        raise ValueError("D4 panel or F-readable definition changed")
    joined = pl.read_parquet(td).join(universe, on="qid", validate="m:1")
    if (len(joined) != 600 or joined.select("qid", "arm").n_unique() != 600
            or set(joined["arm"]) != set(ARMS) or joined.filter(pl.col("pool") != pl.col("pool_d4")).height):
        raise ValueError("T-D rows do not bind to D4")
    t = joined.drop("pool_d4").with_columns(credited=pl.col("rr") > 0)
    groups = {
        "all": t,
        "readable": t.filter("readable"),
        "outside_or_unscored": t.filter(~pl.col("readable")),
        "readable_np": t.filter(pl.col("readable") & (pl.col("pool") == "z_np")),
        "readable_other": t.filter(pl.col("readable") & (pl.col("pool") == "z_other")),
    }
    summary = {}
    for name, rows in groups.items():
        arms = rows.group_by("arm").agg(
            n=pl.len(), raw=pl.col("raw_hit").sum(), retained=pl.col("retained_hit").sum(),
            reach25=pl.col("credited").sum(), mean_rr=pl.col("rr").mean(),
        ).sort("arm")
        paired = rows.select("qid", "arm", "credited").pivot(on="arm", index="qid", values="credited")
        summary[name] = {
            "arms": arms.to_dicts(),
            "reach25_f_only_vs_restart": (paired["f"] & ~paired["restart"]).sum(),
            "reach25_restart_only_vs_f": (paired["restart"] & ~paired["f"]).sum(),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("d4", "td", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.05, whole=True) as scope:
        summary = reduce(args.d4, args.td)
    receipt = {"summary": summary, "scope": scope.report(), "process": process(), "gpu_s": 0}
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
