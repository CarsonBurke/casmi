"""Census the exact case and NP500 candidate rows before fragment evaluation."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.multistep_tic.inputs import ROOT, cases, geometry, lanes, pack_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    opts = parser.parse_args()
    data = opts.data.resolve()
    out = data / ROOT
    out.mkdir(parents=True, exist_ok=True)
    panels = {"np500-table", "np500-table_perm", "w1-disjoint", "h1-k128"}
    output = {}
    with usage.Scope() as measured:
        for panel in lanes(data, panels):
            lane = geometry(panel, data)
            counts = {
                "queries": len(panel.queries),
                "scans": panel.queries["spectra"].list.len().sum(),
                "candidate_rows": len(panel.rows),
                "pack_candidates": pack_counts(lane.pack, panel.rows.filter("ok")["row"].to_numpy()),
            }
            if panel.name != "np500-table_perm":
                targets, _ = cases(lane, data)
                rows = np.r_[targets["t_row"].to_numpy(), targets["r_row"].to_numpy()]
                counts["matched_pairs"] = len(targets)
                counts["severe"] = targets["shared_miss_5"].sum()
                counts["severe_same_formula"] = targets.filter(pl.col("shared_miss_5") & pl.col("same_formula")).height
                counts["pack_pairs"] = pack_counts(lane.pack, rows)
            counts["array_binding"] = lane.arrays
            output[panel.name] = counts
            print(panel.name, {k: v for k, v in counts.items() if k != "array_binding"}, flush=True)
    receipt.write(out / "census.json", {"panels": output, "usage": measured.report()})


if __name__ == "__main__":
    main()
