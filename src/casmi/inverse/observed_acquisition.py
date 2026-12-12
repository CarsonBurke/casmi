"""Portable late precursor correction on any observed owner-by-composition menu."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from casmi.inverse import observed_regime as physical

COLUMNS = tuple(
    i for i, name in enumerate(physical.FEATURES) if not name.startswith(("quality_", "chno_", "peak_"))
)
WIDTH = len(COLUMNS)
CARRIER = tuple(physical.FEATURES[i] for i in COLUMNS)


def observations(batch, scans):
    """Compress repeated energies at one m/z without counting them as independent evidence."""
    scans = np.asarray(scans)
    if (
        scans.ndim != 1
        or scans.dtype.kind not in "iu"
        or (scans < 0).any()
        or not np.array_equal(scans[scans > 0], np.diff(batch.owner_offsets))
    ):
        raise ValueError("invalid observed scans")
    q = np.repeat(np.arange(len(scans)), scans)
    pmz = np.asarray(batch.precursor_mz)
    ad = np.asarray(batch.adduct_id)
    peaks = np.diff(batch.peak_off)
    if (
        not q.size
        or q.shape != pmz.shape
        or q.shape != ad.shape
        or q.shape != peaks.shape
        or not np.isfinite(pmz).all()
        or (pmz <= 0).any()
        or (peaks < 0).any()
    ):
        raise ValueError("invalid acquisition context")
    order = np.lexsort((pmz, ad, q))
    owner, key, mz = q[order], ad[order], pmz[order]
    start = np.flatnonzero(np.r_[True, (np.diff(owner) != 0) | (np.diff(key) != 0) | (np.diff(mz) != 0)])
    counts = np.bincount(owner[start], minlength=len(scans))
    values = np.zeros((len(start), 11), np.float64)
    values[:, 0] = np.diff(np.r_[start, len(owner)])
    values[:, 1] = np.add.reduceat(peaks[order].astype(np.float64), start) / values[:, 0]
    return SimpleNamespace(counts=counts, adduct=key[start], mz=mz[start], values=values)


def coefficients(weights):
    x = np.asarray(weights, np.float64)
    if x.shape != (WIDTH,) or not np.isfinite(x).all():
        raise ValueError("invalid acquisition coefficients")
    return x


def transport(values, weights):
    """Honor the same binary16 feature quantization and fixed accumulation at every call."""
    if values.ndim != 2 or values.shape[1] != WIDTH:
        raise ValueError("wrong evidence basis")
    x = np.asarray(values, np.float16)
    result = np.zeros(len(x), np.float64)
    for i, coefficient in enumerate(coefficients(weights)):
        result += x[:, i].astype(np.float64) * coefficient
    if not np.isfinite(result).all():
        raise ValueError("nonfinite mass adjustment")
    return result


def coordinates(groups):
    """Use a unique address per (owner, formula). Duplicates must receive identical prices."""
    if groups.ndim != 2 or groups.dtype.kind != "i" or (groups < -1).any() or (groups >= 2**32).any():
        raise ValueError("invalid formulation axis")
    i, j = np.nonzero(groups >= 0)
    code = (i.astype(np.uint64) << 32) | groups[i, j].astype(np.uint64)
    keys, inv = np.unique(code, return_inverse=True)
    owner = (keys >> 32).astype(np.int64)
    return (
        (i, j),
        np.bincount(owner, minlength=len(groups)),
        (keys & 0xFFFFFFFF).astype(np.int64),
        inv.ravel(),
    )


def correction(batch, scans, grid, groups, weights):
    """Return float64 increments aligned to pre-reader scores. Zero padding is preserved."""
    positions, counts, formula, inv = coordinates(groups)
    out = np.zeros(groups.shape, np.float64)
    w = coefficients(weights)
    if not len(formula):
        return out
    context = observations(batch, scans)
    x = physical.project(context, batch._vocab, grid, counts, formula)
    out[positions] = transport(x[:, COLUMNS], w)[inv]
    return out
