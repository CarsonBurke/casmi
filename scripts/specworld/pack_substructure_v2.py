"""Build the bounded, signed, resident substructure input pack outside the GPU lease."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.neuralms.fitdata import SEED
from scripts.specworld.substructure_data import PositiveData

SCANS, PEAKS, ANALOG_PEAKS = 3, 64, 48
ARRAYS = ("formula", "target", "mz", "weight", "pmz", "adduct", "ce", "polarity",
          "owner", "scan_ids", "views", "donors", "cal_views", "cal_donors", "cal_owner")


@njit(cache=True)
def top_peaks(scans, offsets, raw_mz, intensity, mz, weight):
    for i, scan in enumerate(scans):
        lo, hi = offsets[scan], offsets[scan + 1]
        strength, mass = intensity[lo:hi], raw_mz[lo:hi]
        good = np.isfinite(strength) & np.isfinite(mass) & (strength > 0) & (mass > 0)
        ix = np.flatnonzero(good)
        order = ix[np.argsort(-strength[ix])][:mz.shape[1]]
        for j, k in enumerate(order):
            mz[i, j] = mass[k]
            weight[i, j] = np.sqrt(strength[k])


@njit(cache=True)
def view_rows(owner, primary, starts, counts, scans, local, out):
    for i in range(len(owner)):
        o, s = owner[i], primary[i]
        out[i, 0] = local[s]
        j = 1
        for at in range(starts[o], starts[o] + counts[o]):
            other = scans[at]
            if other != s:
                if j == out.shape[1]:
                    break
                out[i, j] = local[other]
                j += 1


def role_rows(data, owners, primary, local, *, dropout):
    views = np.zeros((len(owners), SCANS), np.int32)
    donors = np.zeros((len(owners), 8), np.int32)
    for start in range(0, len(owners), 2048):
        part = slice(start, start + 2048)
        view_rows(owners[part], primary[part], data.scan_starts, data.scan_counts, data.scans, local, views[part])
        _, chosen = data.analogs.choose(owners[part], primary[part], dropout=dropout)
        donors[part] = np.where(chosen >= 0, local[chosen.clip(min=0)], 0)
    return views, donors


def pack(out, passes):
    data = PositiveData(SCANS, PEAKS, ANALOG_PEAKS)
    out.mkdir(parents=True, exist_ok=True)
    scans = np.sort(data.scans)
    n = len(scans) + 1
    local = np.zeros(len(data.raw), np.int32)
    local[scans] = np.arange(1, n, dtype=np.int32)
    mz = np.lib.format.open_memmap(out / "mz.npy", mode="w+", dtype=np.float32, shape=(n, PEAKS))
    w = np.lib.format.open_memmap(out / "weight.npy", mode="w+", dtype=np.float16, shape=(n, PEAKS))
    for left in range(0, len(scans), 4096):
        part = scans[left:left + 4096]
        mass = np.zeros((len(part), PEAKS), dtype=np.float32)
        weight = np.zeros_like(mass)
        top_peaks(part, data.raw.peak_off, data.raw.mz, data.raw.intensity, mass, weight)
        dest = slice(left + 1, left + len(part) + 1)
        mz[dest], w[dest] = mass, weight
    mz.flush()
    w.flush()
    raw = data.raw
    precursor = raw.precursor_mz[scans].astype(np.float32)
    adduct = raw.adduct_id[scans]
    arrays = {
        "formula": data.formula, "target": data.target,
        "pmz": np.r_[np.float32(0), np.where(np.isfinite(precursor), precursor, 0)],
        "adduct": np.r_[np.int16(-1), adduct].astype(np.int16),
        "ce": np.pad(raw.ce[scans, :3].astype(np.float32), ((1, 0), (0, 0)), constant_values=np.nan),
        "polarity": np.r_[0, np.sign(raw.adducts.charge[adduct])].astype(np.int8),
        "scan_ids": np.r_[np.int32(-1), scans.astype(np.int32)],
        "owner": np.r_[np.int32(-1), data.scan_member[scans]],
    }
    rng = np.random.default_rng(SEED)
    offsets = rng.integers(data.scan_counts)
    owners = np.arange(len(data.owners), dtype=np.int32)
    views, donors = [], []
    for _ in range(passes):
        view, context = role_rows(data, owners, data.scans[data.scan_starts + offsets], local, dropout=True)
        views.append(view)
        donors.append(context)
        offsets = (offsets + 1) % data.scan_counts
    cal = np.random.default_rng(SEED + 1)
    cal_owner = cal.permutation(len(owners))[:24576].astype(np.int32)
    offset = cal.integers(data.scan_counts[cal_owner])
    cal_views, cal_donors = role_rows(data, cal_owner, data.scans[data.scan_starts[cal_owner] + offset],
                                     local, dropout=False)
    arrays.update(views=np.stack(views), donors=np.stack(donors), cal_owner=cal_owner,
                  cal_views=cal_views, cal_donors=cal_donors)
    for key, value in arrays.items():
        np.save(out / f"{key}.npy", value, allow_pickle=False)
    report = {"format": 1, "vocab": data.vocab, "binding": data.binding, "passes": passes,
              "owners": len(owners), "scans": len(scans),
              "files": {k: receipt.file_digest(out / f"{k}.npy") for k in ARRAYS}}
    (out / "pack.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"owners": len(owners), "scans": len(scans),
                      "bytes": sum(v["bytes"] for v in report["files"].values())}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=4)
    args = parser.parse_args()
    pack(check_unsealed(args.out), args.passes)
