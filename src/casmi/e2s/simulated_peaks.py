"""Selected registered synth2 conditions in the judge's shared PackedSpectra layout."""

from __future__ import annotations

import numpy as np

from casmi.chem import adduct_carrier
from casmi.e2s.kpack import PackedSpectra
from casmi.spectra import LIB_INDEX


def ion_peaks(mz, log_mass):
    """Merge identical predicted masses before normalizing F probability on the ranker's weight scale."""
    keep = np.isfinite(mz) & (mz > 0) & np.isfinite(log_mass)
    if not keep.any():
        return np.empty(0, np.float64), np.empty(0, np.float32)
    mass = mz[keep]
    order = np.argsort(mass, kind="stable")
    mass, logs = mass[order], log_mass[keep][order]
    starts = np.r_[0, np.flatnonzero(mass[1:] != mass[:-1]) + 1]
    weight = np.add.reduceat(np.exp(logs.astype(np.float64) - logs.max()), starts)
    return mass[starts], (weight / weight.sum()).astype(np.float32)


def from_synth2(root, ids, vocabulary):
    """Read a sparse slice by prior_row*conditions+slot. No simulator inference occurs."""
    def load(name):
        return np.load(root / f"{name}.npy", mmap_mode="r")

    at = load("c_at")
    n_conditions = at.shape[1]
    if len(ids) and (ids.min() < 0 or ids.max() >= at.size):
        raise ValueError("Requested synthetic scan is outside the archived condition namespace")
    if len(load("adduct_line")) != len(vocabulary):
        raise ValueError("Synth2 condition adduct vocabulary differs from the registered vocabulary")
    where = np.divmod(ids, n_conditions)
    cov = at[where]
    adduct = load("cond_adduct")[where].astype(np.int64)
    if len(adduct) and (adduct.min() < 0 or adduct.max() >= len(vocabulary)):
        raise ValueError("Invalid archived condition adduct")
    ce, pmz = load("cond_energies")[where], load("cond_pmz")[where]
    charge = vocabulary.charge[adduct]
    carriers = vocabulary.carrier_mass[adduct]
    h = np.zeros(len(vocabulary), np.int64)
    for i, name in enumerate(vocabulary.names):
        _, carrier = adduct_carrier(name)
        h[i] = carrier.get("H", 0) if carrier else 0
    mz_data, log_mass = load("c_ion_mz"), load("c_ion_logp")
    valid = (cov >= 0) & (cov < len(mz_data)) & (abs(charge) == 1) & np.isfinite(pmz) & (pmz > 0)
    empty = (np.empty(0, np.float64), np.empty(0, np.float32))
    peaks = [ion_peaks(mz_data[i], log_mass[i]) if ok else empty for i, ok in zip(cov, valid, strict=True)]
    masses, weights = zip(*peaks, strict=True) if peaks else ((), ())
    lengths = np.array([len(x) for x in masses], dtype=np.int64)
    return PackedSpectra(
        mz=np.concatenate(masses) if peaks else empty[0],
        w=np.concatenate(weights) if peaks else empty[1], off=np.r_[0, np.cumsum(lengths)], feat=None,
        adduct_id=adduct, lib_id=np.full(len(ids), LIB_INDEX["unknown"], np.int64),
        domain_id=np.zeros(len(ids), np.int64), ce=ce, precursor_mz=pmz,
        charge=charge, carrier_mass=carriers, carrier_h=h[adduct], kept=valid & (lengths > 0),
    )
