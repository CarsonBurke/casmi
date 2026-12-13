from __future__ import annotations

import json

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.pipeline.crossfit import OUT, roster

PEAKS = 96
DIR = OUT / "pack"


@njit(cache=True, parallel=True)
def _top(mz_all, it_all, off, scans, mz, inten, count):
    for i in prange(len(scans)):
        a, b = off[scans[i]], off[scans[i] + 1]
        n = b - a
        it = it_all[a:b]
        keep = np.sort(np.argsort(-it)[:PEAKS]) if n > PEAKS else np.arange(n)
        top = it.max() if n else 1.0
        for j, k in enumerate(keep):
            mz[i, j] = mz_all[a + k]
            inten[i, j] = it[k] / top
        count[i] = len(keep)


def build() -> dict:
    from casmi.core.chem import ELECTRON, parse_adduct
    from casmi.core.spectra import SpectrumStore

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
    abs_z = np.array([float(abs(p.charge)) for p in parsed], np.float64)
    offset = np.array([float(p.charge * ELECTRON - p.delta_mass) for p in parsed], np.float64)
    n_mol = np.array([float(p.n_mol) for p in parsed], np.float64)
    pos_lut = np.array([p.charge > 0 for p in parsed], bool)
    adduct = store.adduct_id[scans].astype(np.int16)
    precursor = store.precursor_mz[scans].astype(np.float64)
    neutral = (precursor * abs_z[adduct] + offset[adduct]) / n_mol[adduct]
    ce = store.ce[scans]
    has_ce = np.isfinite(ce).any(axis=1)
    with np.errstate(all="ignore"):
        ce3 = np.stack([np.nanmin(ce, 1), np.nanmean(ce, 1), np.nanmax(ce, 1)], axis=1)
    ce3 = np.nan_to_num(ce3, nan=0.0).astype(np.float32)
    row_of = np.full(len(store), -1, np.int32)
    row_of[scans] = np.arange(len(scans), dtype=np.int32)
    inten16 = inten.astype(np.float16)
    owner = store.meta["mol_id"].to_numpy()[scans]
    shared = _shared_mask(mz, inten16, count, owner)
    arrays = dict(mz=mz, inten=inten16, count=count, precursor=precursor, neutral=neutral, adduct=adduct,
                  positive=pos_lut[adduct], ce=ce3, has_ce=has_ce, row_of=row_of, shared=shared)
    for name, a in arrays.items():
        tmp = DIR / f"{name}.tmp.npy"
        np.save(tmp, a)
        tmp.replace(DIR / f"{name}.npy")
    manifest = {"scans": int(len(scans)), "peaks": PEAKS, "adducts": names, "shared": int(shared.sum())}
    tmp_m = DIR / "manifest.tmp.json"
    tmp_m.write_text(json.dumps(manifest) + "\n")
    tmp_m.replace(DIR / "manifest.json")
    return manifest


def _shared_mask(mz: np.ndarray, inten: np.ndarray, count: np.ndarray, owner: np.ndarray) -> np.ndarray:
    import hashlib

    digest = np.frombuffer(
        b"".join(hashlib.blake2b(mz[i, : count[i]].tobytes() + inten[i, : count[i]].tobytes(), digest_size=8).digest() for i in range(len(count))),
        np.uint64,
    )
    frame = pl.DataFrame({"row": np.arange(len(count)), "digest": digest, "owner": owner.astype(np.int64), "count": count.astype(np.int64)})
    crossing = frame.filter(pl.col("count") >= 3).group_by("digest").agg(pl.col("owner").n_unique().alias("owners")).filter(pl.col("owners") > 1)
    return frame["digest"].is_in(crossing["digest"].implode()).to_numpy() & (count >= 3)


def find_shared_store_scans(scans: np.ndarray, mol_ids: np.ndarray, store=None) -> np.ndarray:
    from casmi.core.spectra import SpectrumStore

    scans = np.asarray(scans, np.int64)
    mol_ids = np.asarray(mol_ids, np.int64)
    if not len(scans):
        return np.zeros(0, bool)
    store = SpectrumStore() if store is None else store
    mz = np.zeros((len(scans), PEAKS), np.float32)
    inten = np.zeros((len(scans), PEAKS), np.float32)
    count = np.zeros(len(scans), np.int16)
    _top(store.mz, store.intensity, store.peak_off, scans, mz, inten, count)
    return _shared_mask(mz, inten.astype(np.float16), count, mol_ids)


def shared_spectra() -> np.ndarray:
    p = load()
    table = roster.load()
    owner = np.full(len(p["count"]), -1, np.int64)
    for mol, scans in zip(table["mol_id"].to_list(), table["all_scans"].to_list(), strict=True):
        owner[np.asarray(p["row_of"])[np.asarray(scans)]] = mol
    shared = _shared_mask(np.asarray(p["mz"]), np.asarray(p["inten"]), np.asarray(p["count"]), owner)
    tmp = DIR / "shared.tmp.npy"
    np.save(tmp, shared)
    tmp.replace(DIR / "shared.npy")
    manifest = dict(p["manifest"], shared=int(shared.sum()))
    tmp_m = DIR / "manifest.tmp.json"
    tmp_m.write_text(json.dumps(manifest) + "\n")
    tmp_m.replace(DIR / "manifest.json")
    return shared


def load(mmap: bool = True) -> dict[str, np.ndarray]:
    out = {p.stem: np.load(p, mmap_mode="r" if mmap else None) for p in sorted(DIR.glob("*.npy"))}
    out["manifest"] = json.loads((DIR / "manifest.json").read_text())
    return out


if __name__ == "__main__":
    import sys

    print(int(shared_spectra().sum()) if sys.argv[1:] == ["shared"] else build())
