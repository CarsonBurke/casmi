"""Low-peak distribution per source: relative intensity (to each spectrum's max) of every stored peak.

Reads the cleaned stores (`corpus`, `library`, `test`: all `_clean_peaks`, top-512, no relative floor) and the raw
competition train/test parquet (before cleaning). Per source: fraction of peaks below 0.1/0.5/1/2/5 % of base,
quantiles of the per-spectrum minimum relative intensity, the fraction of spectra whose minimum is >= 0.99 %
(a ~1 % floor), peak-count quantiles.

    python scripts/floor/sources.py --out data/tmp/floor_20261120/sources.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import usage

DATA = Path(__file__).resolve().parents[2] / "data"
CUTS = (0.001, 0.005, 0.01, 0.02, 0.05)
CHUNK = 1 << 16  # spectra per chunk


class Acc:
    def __init__(self):
        self.below = np.zeros(len(CUTS), np.int64)
        self.peaks = 0
        self.mins: list[np.ndarray] = []
        self.counts: list[np.ndarray] = []

    def add(self, off: np.ndarray, inten: np.ndarray) -> None:
        n = np.diff(off)
        keep = n > 0
        if not keep.any():
            return
        seg = np.repeat(np.arange(len(n)), n)
        v = np.where(np.isfinite(inten) & (inten > 0), inten, 0.0).astype(np.float64)
        mx = np.zeros(len(n))
        np.maximum.at(mx, seg, v)
        rel = v / np.where(mx[seg] > 0, mx[seg], 1.0)
        pos = v > 0
        r = rel[pos]
        self.below += (r[:, None] < np.asarray(CUTS)[None, :] - 1e-9).sum(0)
        self.peaks += r.size
        mn = np.full(len(n), np.inf)
        np.minimum.at(mn, seg[pos], r)
        npos = np.bincount(seg[pos], minlength=len(n))
        ok = npos > 0
        self.mins.append(mn[ok])
        self.counts.append(npos[ok])

    def report(self) -> dict:
        if not self.mins:
            return {}
        mins, counts = np.concatenate(self.mins), np.concatenate(self.counts)
        multi = counts >= 3
        return dict(
            spectra=int(mins.size), peaks=int(self.peaks),
            frac_peaks_below={f"{c:g}": float(b / self.peaks) for c, b in zip(CUTS, self.below)},
            spectrum_min_q01_q10_q50_q90=np.quantile(mins, [.01, .1, .5, .9]).tolist(),
            frac_spectra_min_ge_0p99pct=float((mins[multi] >= 0.0099).mean()) if multi.any() else None,
            frac_spectra_min_ge_0p1pct=float((mins[multi] >= 0.00099).mean()) if multi.any() else None,
            peak_count_q50_q95=np.quantile(counts, [.5, .95]).tolist(),
        )


def store(root: Path, out: dict, prefix: str) -> None:
    meta = pl.read_parquet(root / "meta.parquet", columns=["lib"])
    off = np.load(root / "peak_off.npy", mmap_mode="r")
    inten = np.load(root / "intensity.npy", mmap_mode="r")
    libs = meta["lib"].to_numpy()
    accs: dict[str, Acc] = {}
    for s in range(0, len(libs), CHUNK):
        e = min(s + CHUNK, len(libs))
        o = np.asarray(off[s:e + 1])
        chunk = np.asarray(inten[o[0]:o[-1]])
        o = o - o[0]
        lib = libs[s:e]
        for name in np.unique(lib):
            idx = np.flatnonzero(lib == name)
            n = (o[idx + 1] - o[idx])
            sel = np.concatenate([np.arange(o[i], o[i + 1]) for i in idx]) if idx.size < 64 else \
                np.repeat(o[idx], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
            accs.setdefault(name, Acc()).add(np.concatenate([[0], np.cumsum(n)]), chunk[sel])
    out[prefix] = {k: a.report() for k, a in sorted(accs.items())}


def raw(path: Path, out: dict, prefix: str, by: str | None) -> None:
    pf = pq.ParquetFile(path)
    accs: dict[str, Acc] = {}
    cols = ["ms2_normalized_intensities"] + ([by] if by else [])
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        lst = t.column("ms2_normalized_intensities").combine_chunks()
        o = lst.offsets.to_numpy().astype(np.int64)
        vals = lst.values.to_numpy(zero_copy_only=False)
        o = o - o[0]
        groups = t.column(by).to_numpy(zero_copy_only=False) if by else np.full(len(o) - 1, "all", object)
        for name in np.unique(groups):
            idx = np.flatnonzero(groups == name)
            n = o[idx + 1] - o[idx]
            sel = np.repeat(o[idx], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
            accs.setdefault(str(name), Acc()).add(np.concatenate([[0], np.cumsum(n)]), vals[sel])
    out[prefix] = {k: a.report() for k, a in sorted(accs.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out: dict = {}
    with usage.Scope(interval=0.2) as scope:
        store(DATA / "test/spectra_store", out, "store:test")
        store(DATA / "corpus/spectra_store", out, "store:corpus")
        raw(DATA / "raw/competition/test.parquet", out, "raw:test", None)
        raw(DATA / "raw/competition/train.parquet", out, "raw:train", "ingest_lib")
    out["usage"] = scope.report()
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
