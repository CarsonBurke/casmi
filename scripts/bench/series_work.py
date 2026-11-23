"""Count blind fit-independent scoring work on signed known-formula rosters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.bench.series_guard import frozen

ARMS = ("enveda-series", "np-series")


def count(arm: Path) -> tuple[dict, pl.DataFrame]:
    catalogue, inputs = arm / "catalogue-v1", arm / "input-v1"
    catalogue_manifest, input_manifest = catalogue / "manifest.json", inputs / "manifest.json"
    source = json.loads(catalogue_manifest.read_text())
    if source["inputs"] != receipt.file_digest(input_manifest):
        raise ValueError("roster and native acquisition input receipts differ")
    roster = frozen(catalogue, "rosters.parquet")
    queries = frozen(inputs, "input/queries.parquet")
    work = roster.join(queries, on="molecule_id", validate="1:1")
    if len(work) != len(queries) or len(work) != len(roster):
        raise ValueError("roster and native acquisition bags must match exactly")
    spectra = "input/spectra_store"
    meta = frozen(inputs, f"{spectra}/meta.parquet")
    native = json.loads(input_manifest.read_text())["outputs"]
    energies = inputs / spectra / "ce.npy"
    if receipt.file_digest(energies) != native[f"{spectra}/ce.npy"]:
        raise ValueError("native collision-energy array changed")
    ce = np.load(energies, allow_pickle=False)
    if len(ce) != len(meta):
        raise ValueError("native acquisition and collision-energy rows differ")

    # F receives float32 precursor and CE, plus these embedding IDs. Literal CE
    # vectors are conservative because F summarizes them. The adduct ID encodes
    # the charge, which determines the collator's polarity index.
    base = meta.select("adduct_id", "lib_id", "domain_id", "mode").rows()
    precursor = meta["precursor_mz"].cast(pl.Float32).to_numpy()
    ce = np.where(np.isfinite(ce), ce, np.nan)
    scans = [(*labels, v.tobytes(), values.tobytes()) for labels, v, values in zip(base, precursor, ce, strict=True)]
    peak_counts = meta["n_peaks"].to_numpy()
    owners = meta["mol_id"].to_numpy()
    seen = np.zeros(len(meta), dtype=bool)
    full_pairs = shortlist_pairs = full_conditions = shortlist_conditions = full_peaks = shortlist_peaks = 0
    for row in work.iter_rows(named=True):
        ids = np.asarray(row["spectra"], dtype=np.int64)
        if (not ids.size or np.any(ids < 0) or np.any(ids >= len(meta)) or np.unique(ids).size != ids.size
                or np.any(seen[ids]) or np.any(owners[ids] != row["mol_id"])):
            raise ValueError("native spectrum rows must uniquely belong to their signed owner")
        seen[ids] = True
        count_scans = len(ids)
        count_conditions = len({scans[i] for i in ids})
        count_peaks = int(peak_counts[ids].sum())
        width = row["isomer_stop"] - row["isomer_start"]
        shortlist = min(width, 500)
        full_pairs += width * count_scans
        shortlist_pairs += shortlist * count_scans
        full_conditions += width * count_conditions
        shortlist_conditions += shortlist * count_conditions
        full_peaks += width * count_peaks
        shortlist_peaks += shortlist * count_peaks
    if not seen.all():
        raise ValueError("some native acquisitions have no roster owner")
    return {
        "catalogue": receipt.file_digest(catalogue_manifest),
        "inputs": receipt.file_digest(input_manifest),
        "bags": len(work),
        "scans": len(meta),
        "drawings": int((roster["isomer_stop"] - roster["isomer_start"]).sum()),
        "drawings_cap500": int((roster["isomer_stop"] - roster["isomer_start"]).clip(upper_bound=500).sum()),
        "drawing_scan": full_pairs,
        "drawing_scan_cap500": shortlist_pairs,
        "drawing_condition": full_conditions,
        "drawing_condition_cap500": shortlist_conditions,
        "drawing_stored_peak": full_peaks,
        "drawing_stored_peak_cap500": shortlist_peaks,
    }, roster.select("formula", "isomer_start", "isomer_stop")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope(whole=True, interval=0.05) as scope:
        counts, rosters = {}, []
        for arm in ARMS:
            counts[arm], roster = count(args.data / "bench" / arm)
            rosters.append(roster)
        joined = pl.concat(rosters).sort("isomer_start")
        if joined["formula"].n_unique() != len(joined) or joined.select(
            (pl.col("isomer_start") < pl.col("isomer_stop").shift()).any()
        ).item():
            raise ValueError("drawing windows overlap across query bags")
        overall = {key: sum(row[key] for row in counts.values()) for key, value in counts[ARMS[0]].items()
                   if isinstance(value, int)}
    receipt.write(args.report, {"scope": scope.report(), "arms": counts, "overall": overall,
                                "builder": receipt.file_digest(Path(__file__))})


if __name__ == "__main__":
    main()
