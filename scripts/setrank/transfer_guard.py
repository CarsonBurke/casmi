"""Check that held H1 acquisitions have no exact or processed copy in NP500 fit bags."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.mirrors import PREC, copies_in
from casmi.receipt import receipt, write
from scripts.bench.series_copies import Reference, audit

NP_STORE = Path("bench/np-series/input-v1/input/spectra_store")
H1_STORE = Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store")
ARRAYS = ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy")


def read_selected(path: Path, queries: Path) -> Reference:
    scans = (pl.read_parquet(queries, columns=["scans"])["scans"]
             .explode(empty_as_null=True).drop_nulls().unique().sort().to_numpy())
    meta = pl.read_parquet(path / "meta.parquet", columns=["mode", "precursor_mz"])[scans]
    offset, mz, intensity = (np.load(path / f"{array}.npy", mmap_mode="r")
                             for array in ("peak_off", "mz", "intensity"))
    slices = [slice(offset[scan], offset[scan + 1]) for scan in scans]
    off = np.r_[0, np.cumsum(offset[scans + 1] - offset[scans])]
    return Reference(meta, meta["precursor_mz"].to_numpy(), np.concatenate([mz[s] for s in slices]),
                     np.concatenate([intensity[s] for s in slices]), off)


def exact_copies(reference: Reference, held_start: int) -> int:
    seen = defaultdict(list)
    count = 0
    for row, (mode, precursor) in enumerate(reference.meta.iter_rows()):
        if mode is None or precursor is None or not np.isfinite(precursor):
            continue
        sl = slice(reference.peak_off[row], reference.peak_off[row + 1])
        if sl.start == sl.stop:
            continue
        hash_ = hashlib.sha256(reference.mz[sl].astype("<f8").tobytes())
        hash_.update(reference.intensity[sl].astype("<f8").tobytes())
        key = (mode, hash_.digest())
        if row < held_start:
            seen[key].append(precursor)
        else:
            count += sum(abs(precursor - other) <= PREC for other in seen.get(key, ()))
    return count


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--pack", type=Path, required=True, help="directory containing shared and H1 sidecars")
    args = cli.parse_args()
    np_path, h_path = (args.pack / f"{name}.queries.parquet" for name in ("np500_shared", "h1"))
    np_store, h_store = (args.data / name for name in (NP_STORE, H1_STORE))
    x, h = read_selected(np_store, np_path), read_selected(h_store, h_path)
    reference = Reference(pl.concat([x.meta, h.meta], how="vertical_relaxed"),
                          np.r_[x.precursor_mz, h.precursor_mz], np.r_[x.mz, h.mz],
                          np.r_[x.intensity, h.intensity], np.r_[x.peak_off, h.peak_off[1:] + x.peak_off[-1]])
    indices = np.arange(len(x) + len(h), dtype=np.int64)
    witness, counts = audit(reference, indices[len(x):], indices < len(x))
    exact = exact_copies(reference, len(x))
    equal_count = len(copies_in(x, h.mz, h.intensity, h.peak_off, h.precursor_mz, h.meta["mode"].to_numpy(), n_min=1))
    report = {"np500_physical_scans": len(x), "h1_physical_scans": len(h), **counts,
              "processed_copies": witness.height, "exact_copies": exact, "equal_count_copy_scans": equal_count,
              "binding": receipt({"np500_queries": np_path, "h1_queries": h_path,
                                  "np500_pack": args.pack / "np500_shared.npz", "h1_pack": args.pack / "h1.npz",
                                  "np500_store": [np_store / p for p in ARRAYS],
                                  "h1_store": [h_store / p for p in ARRAYS]}, {})}
    write(args.pack / "h1-acquisition-guard.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "binding"}), flush=True)
    if exact or equal_count or witness.height:
        raise ValueError("external acquisitions intersect the fit panel")


if __name__ == "__main__":
    main()
