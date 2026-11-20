"""Bind the exact S2 physical inputs for a frozen c2 assignment baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest

FRESH = Path("data/splits/panel_policy_fresh.parquet")
DRAWINGS = Path("data/e2s/kgroups/smiles.parquet")
CELLS = ("aa", "ab", "ba", "bb")


def requests(pack):
    fresh = pl.read_parquet(FRESH, columns=["formula"])["formula"].drop_nulls().unique().implode()
    paired = pl.read_parquet(pack / "pairs.parquet").filter(
        pl.col("split") == "test", ~pl.col("formula").is_in(fresh), pl.all_horizontal(pl.col(*CELLS) >= 0))
    long = paired.select("formula", *CELLS).unpivot(index="formula", value_name="instance").drop("variable").unique()
    keys = np.load(pack / "instance_key.npy", mmap_mode="r")[long["instance"].to_numpy()]
    req = long.with_columns(row=pl.Series((keys >> 32).astype(np.int64)),
                            spectrum_row=pl.Series((keys & (2**32 - 1)).astype(np.int64)))
    if req.select("row", "spectrum_row").is_duplicated().any():
        raise ValueError("A physical drawing/scan pair was assigned inconsistent formulas")
    values = (pl.scan_parquet(DRAWINGS).join(req.select("row").unique().lazy(), on="row", how="semi")
              .collect(engine="streaming"))
    bound = req.join(values, on="row", how="left", validate="m:1").sort("row", "spectrum_row")
    if bound["smiles"].null_count():
        raise ValueError("The assignment pack has a row outside the kgroups spelling table")
    return bound, paired.height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        req, pairs = requests(args.pack)
        req.write_parquet(args.out / "requests.parquet")
        bindings = {str(p): file_digest(p) for p in (args.pack / "pairs.parquet", args.pack / "instance_key.npy", FRESH, DRAWINGS)}
    result = {"pairs": pairs, "requests": req.height, "bindings": bindings,
              "scope": scope.report(), "main": usage.process()}
    (args.out / "usage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
