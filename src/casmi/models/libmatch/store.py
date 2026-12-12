"""Per-spectrum arrays of the reference library for the reference reader, computed once per library store version.

For every row of `data/library/spectra_store` (the corpus rows first, so corpus store rows index it alike):
  mz, inten   top `K` peaks by intensity, re-sorted by m/z, padded with zeros; intensity scaled to the row's maximum
              (float32 m/z, float16 intensity)
  n           peaks kept
  accurate    any stored m/z carries a third decimal (an accurate-mass spectrum whatever its instrument label);
              the instrument-based `high_res` flag drops 45% of such spectra
  mode        0 positive, 1 negative; adduct, domain, lib: the store's codes
  precursor   precursor m/z (float32)
  ce_unit     0 unknown, 1 eV, 2 NCE, 3 V (corpus/library spectra.parquet `ce_units`)
  ce_lo, ce_hi  smallest and largest collision energy (NaN when absent)

    python -m casmi.libmatch.store      # writes data/libmatch/store/<mz.npy version>/
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.cache import file_arrays
from casmi.data.library import reference_store
from casmi.spectra import LIBRARY, ROOT

K = 128
ROOT_DIR = ROOT / "data/libmatch/store" / f"k{K}"
CE_UNITS = {"unknown": 0, "eV": 1, "NCE": 2, "V": 3}


@njit(parallel=True, cache=True)
def _top_peaks(mz, inten, off, k):
    n = len(off) - 1
    out_mz = np.zeros((n, k), np.float32)
    out_in = np.zeros((n, k), np.float32)
    cnt = np.zeros(n, np.int16)
    acc = np.zeros(n, np.bool_)
    for i in prange(n):
        m = mz[off[i]:off[i + 1]]
        x = inten[off[i]:off[i + 1]]
        for v in m:
            if abs(v * 100.0 - np.round(v * 100.0)) > 1e-3:
                acc[i] = True
                break
        if len(m) == 0:
            continue
        order = np.argsort(-x)[:k]
        order = order[np.argsort(m[order])]
        top = x[order].max()
        if top <= 0:
            continue
        for j in range(len(order)):
            out_mz[i, j] = m[order[j]]
            out_in[i, j] = x[order[j]] / top
        cnt[i] = len(order)
    return out_mz, out_in, cnt, acc


def _compute() -> dict[str, np.ndarray]:
    store = reference_store()
    mz, inten, cnt, acc = _top_peaks(store.mz, store.intensity, store.peak_off, K)
    inten = inten.astype(np.float16)
    meta = store.meta
    units = pl.concat([
        pl.read_parquet(ROOT / "data/corpus/spectra.parquet", columns=["spec_id", "ce_units"]),
        pl.read_parquet(LIBRARY / "spectra.parquet", columns=["spec_id", "ce_units"]),
    ])
    unit = meta.select("spec_id").join(units, on="spec_id", how="left", maintain_order="left")["ce_units"]
    if unit.len() != len(store) or unit.null_count():
        raise ValueError("every store row needs its ce_units record")
    ce = store.ce.astype(np.float32)
    return {
        "mz": mz, "inten": inten, "n": cnt, "accurate": acc,
        "mode": (meta["mode"] == "negative").to_numpy().astype(np.int8),
        "adduct": store.adduct_id.astype(np.int16), "domain": store.domain_id.astype(np.int8),
        "lib": store.lib_id.astype(np.int8), "precursor": store.precursor_mz.astype(np.float32),
        "ce_unit": unit.replace_strict(CE_UNITS).to_numpy().astype(np.int8),
        "ce_lo": np.nanmin(np.where(np.isnan(ce), np.inf, ce), axis=1).astype(np.float32),
        "ce_hi": np.nanmax(np.where(np.isnan(ce), -np.inf, ce), axis=1).astype(np.float32),
        "mol_id": store.mol_id.astype(np.int64),
    }


def arrays() -> dict[str, np.ndarray]:
    out = file_arrays(ROOT_DIR, LIBRARY / "spectra_store" / "mz.npy", _compute)
    for name in ("ce_lo", "ce_hi"):
        a = out[name]
        out[name] = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
    return out


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope() as scope:
        a = arrays()
    print({k: (v.shape, v.dtype) for k, v in a.items()}, scope.report())
