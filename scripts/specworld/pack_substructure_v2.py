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
          "owner", "scan_ids", "views", "donors", "cal_views", "cal_donors", "cal_owner", "cal_swap")
CAL_FIT = 16384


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


def counterfactual_rows(data, owners, physical, donor_phys):
    """Nearest-mass V4 swaps with different formulas, keys and scan copy closures."""
    query = physical[:, 0]
    raw = data.raw
    pmz = raw.precursor_mz[query]
    strata = raw.adduct_id[query].astype(np.int64) * 256 + raw.domain_id[query]
    formula = data.formula[owners]
    keys = data.keys[owners]
    roots = np.where(physical >= 0, data.analogs.roots[physical.clip(min=0)], -1)
    donor_owners = np.where(donor_phys >= 0, data.scan_member[donor_phys.clip(min=0)], -1)
    donor_roots = np.where(donor_phys >= 0, data.analogs.roots[donor_phys.clip(min=0)], -1)
    donor_keys = np.where(donor_owners >= 0, data.keys[donor_owners.clip(min=0)], "")
    swap = np.full(len(owners), -1, np.int32)
    for subset in (np.arange(CAL_FIT), np.arange(CAL_FIT, len(owners))):
        for stratum in np.unique(strata[subset]):
            pool = subset[(strata[subset] == stratum) & np.isfinite(pmz[subset])]
            order = pool[np.argsort(pmz[pool], kind="stable")]
            offsets = np.r_[np.arange(-32, 0), np.arange(1, 33)]
            for start in range(0, len(order), 256):
                positions = np.arange(start, min(len(order), start + 256))
                left = order[positions]
                right = order[(positions[:, None] + offsets).clip(0, len(order) - 1)]
                a, b = roots[left, None, :, None], roots[right, None, :]
                shared_root = ((a == b) & (a >= 0)).any(axis=(-1, -2))
                safe = ((keys[left, None] != keys[right]) &
                        (formula[left, None] != formula[right]).any(-1) & ~shared_root)
                safe &= ~(donor_keys[right] == keys[left, None, None]).any(-1)
                safe &= ~(donor_keys[left, None] == keys[right, None]).any(-1)
                safe &= ~((a == donor_roots[right, None, :]) & (a >= 0)).any(axis=(-1, -2))
                safe &= ~((donor_roots[left, None, :, None] == b) & (b >= 0)).any(axis=(-1, -2))
                cost = np.where(safe, abs(pmz[left, None] - pmz[right]), np.inf)
                best = np.argmin(cost, axis=1)
                row = np.arange(len(left))
                good = np.isfinite(cost[row, best])
                swap[left[good]] = right[row[good], best[good]]
    if (swap[:CAL_FIT] >= 0).sum() < 15000 or (swap[CAL_FIT:] >= 0).sum() < 7500:
        raise ValueError("signed counterfactual tape has insufficient coverage")
    return swap


def write_controls(data, out):
    """Extend the same signed resident pack with a compact calibration tape."""
    owner = np.load(out / "cal_owner.npy", allow_pickle=False)
    ids = np.load(out / "scan_ids.npy", allow_pickle=False)
    views = ids[np.load(out / "cal_views.npy", allow_pickle=False)]
    donors = ids[np.load(out / "cal_donors.npy", allow_pickle=False)]
    np.save(out / "cal_swap.npy", counterfactual_rows(data, owner, views, donors), allow_pickle=False)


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
    write_controls(data, out)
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
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if args.controls_only:
        data = PositiveData(SCANS, PEAKS, ANALOG_PEAKS)
        meta = json.loads((out / "pack.json").read_text())
        if meta["binding"] != data.binding:
            raise ValueError("controls address a different signed pack")
        write_controls(data, out)
        meta["files"]["cal_swap"] = receipt.file_digest(out / "cal_swap.npy")
        (out / "pack.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        pack(out, args.passes)
