"""Spectra of every roster bag as fixed-width arrays a GPU indexes directly: no per-step host work for peaks.

Per scan: its `PEAKS` most intense peaks, sorted by m/z (`mz` float32, `inten` float16 relative to the scan's base
peak, zero-padded), the measured precursor m/z, adduct id, adduct-corrected neutral mass, polarity and collision
energies (min, mean, max eV; NaN -> 0 with `has_ce`). `row_of[scan]` maps a spectrum-store row to its pack row.

    uv run python -m casmi.crossfit.pack
"""

from __future__ import annotations

import json

import numpy as np
from numba import njit, prange

from casmi.crossfit import OUT, roster

PEAKS = 96
DIR = OUT / "pack"


@njit(cache=True, parallel=True)
def _top(mz_all, it_all, off, scans, mz, inten, count):
    for i in prange(len(scans)):
        a, b = off[scans[i]], off[scans[i] + 1]
        n = b - a
        it = it_all[a:b]
        if n > PEAKS:
            keep = np.sort(np.argsort(-it)[:PEAKS])  # the store keeps peaks in m/z order
        else:
            keep = np.arange(n)
        top = it.max() if n else 1.0
        for j, k in enumerate(keep):
            mz[i, j] = mz_all[a + k]
            inten[i, j] = it[k] / top
        count[i] = len(keep)


def build() -> dict:
    from casmi.chem import parse_adduct
    from casmi.spectra import SpectrumStore

    table = roster.load()
    scans = np.unique(table["all_scans"].explode().to_numpy()).astype(np.int64)
    store = SpectrumStore()
    DIR.mkdir(parents=True, exist_ok=True)
    mz = np.zeros((len(scans), PEAKS), np.float32)
    inten = np.zeros((len(scans), PEAKS), np.float32)
    count = np.zeros(len(scans), np.int16)
    _top(store.mz, store.intensity, store.peak_off, scans, mz, inten, count)
    names = store.adducts.names
    parsed = [parse_adduct(a) for a in names]
    adduct = store.adduct_id[scans].astype(np.int16)
    precursor = store.precursor_mz[scans].astype(np.float64)
    neutral = np.array([parsed[a].neutral_mass(p) for a, p in zip(adduct.tolist(), precursor.tolist(), strict=True)])
    ce = store.ce[scans]
    has_ce = np.isfinite(ce).any(axis=1)
    with np.errstate(all="ignore"):
        ce3 = np.stack([np.nanmin(ce, 1), np.nanmean(ce, 1), np.nanmax(ce, 1)], axis=1)
    ce3 = np.nan_to_num(ce3, nan=0.0).astype(np.float32)
    row_of = np.full(len(store), -1, np.int32)
    row_of[scans] = np.arange(len(scans), dtype=np.int32)
    arrays = dict(mz=mz, inten=inten.astype(np.float16), count=count, precursor=precursor, neutral=neutral, adduct=adduct,
                  positive=np.array([parsed[a].charge > 0 for a in adduct.tolist()]), ce=ce3, has_ce=has_ce, row_of=row_of)
    for name, a in arrays.items():
        np.save(DIR / f"{name}.npy", a)
    manifest = {"scans": int(len(scans)), "peaks": PEAKS, "adducts": names}
    (DIR / "manifest.json").write_text(json.dumps(manifest) + "\n")
    return manifest


def load(mmap: bool = True) -> dict[str, np.ndarray]:
    out = {p.stem: np.load(p, mmap_mode="r" if mmap else None) for p in sorted(DIR.glob("*.npy"))}
    out["manifest"] = json.loads((DIR / "manifest.json").read_text())
    return out


if __name__ == "__main__":
    print(build())
