"""Share of each reader's kept peaks (strongest K: writer 64, inverse / fwd-v2 128, store 512) below 1 % of base,
by count and by sqrt-intensity (the inverse's scaling), on the visible placeholder and the np-ex corpus rows.

    python scripts/floor/kept.py --out data/tmp/floor_20261120/kept.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage

DATA = Path(__file__).resolve().parents[2] / "data"


def read(root: Path, lib: str | None):
    off = np.load(root / "peak_off.npy", mmap_mode="r")
    inten = np.load(root / "intensity.npy", mmap_mode="r")
    rows = np.arange(len(off) - 1) if lib is None else np.flatnonzero(
        pl.read_parquet(root / "meta.parquet", columns=["lib"])["lib"].to_numpy() == lib)
    return [np.sort(np.asarray(inten[off[r]:off[r + 1]], np.float64))[::-1] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {}
    with usage.Scope(interval=0.1) as scope:
        for name, spectra in [("placeholder", read(DATA / "test/spectra_store", None)),
                              ("np-ex corpus", read(DATA / "corpus/spectra_store", "enveda-np-examples")),
                              ("enveda-180 corpus (first 20k)", read(DATA / "corpus/spectra_store", "enveda-180")[:20000])]:
            res = {}
            for k in (64, 128, 512):
                cnt, sq, kth = [], [], []
                for v in spectra:
                    v = v[v > 0][:k]
                    if v.size == 0:
                        continue
                    r = v / v[0]
                    low = r < 0.01
                    cnt.append(low.mean())
                    sq.append(np.sqrt(r[low]).sum() / np.sqrt(r).sum())
                    kth.append(r[-1])
                res[f"top{k}"] = dict(spectra=len(cnt), low_count_share=float(np.mean(cnt)),
                                      low_sqrt_share=float(np.mean(sq)),
                                      frac_spectra_with_low=float(np.mean(np.asarray(cnt) > 0)),
                                      kth_rel_q50=float(np.median(kth)))
            out[name] = res
    out["usage"] = scope.report()
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
