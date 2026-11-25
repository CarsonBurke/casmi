"""Bind the np500 peak-shuffle lanes to physical acquisition boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.analog_ctx.coverage import checked, panel_inputs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    inputs = {}
    queries, _ = panel_inputs(args.data, "np500", inputs)
    manifest = args.pack / "pack.json"
    metadata = json.loads(manifest.read_text())
    paths = metadata["outputs"]
    if metadata["inputs"]["np500"]["queries.parquet"] != inputs["np500"]["queries.parquet"]:
        raise ValueError("the packed queries differ from the physical acquisition release")
    rows = pl.read_parquet(checked(args.pack / "rows.parquet", paths["rows.parquet"]), columns=["qid", "hyp"])
    indexed = rows.unique().sort("hyp").join(queries.select("qid", "spectra"), on="qid", validate="1:1",
                                              maintain_order="left")
    starts = np.load(checked(args.pack / "right/block_start.npy", paths["right/block_start.npy"]))
    counts = indexed["spectra"].list.len().to_numpy()
    blocks = (counts + 2) // 3
    if not np.array_equal(starts, np.cumsum(blocks) - blocks):
        raise ValueError("the physical scans do not match the packed acquisition blocks")
    layers = [min(3, n - start) for n in counts.tolist() for start in range(0, n, 3)]
    receipt.write(args.out, {"pack": receipt.file_digest(manifest), "block_scan_counts": layers})


if __name__ == "__main__":
    main()
