"""The Structure model's spectrum features (`scripts/discovery/refit/refit_spectra_features.py`) for a unit's scans:
one sparse vector per unit over 65,536 hashed mass, loss, nominal, isotope, precursor and condition channels, each
channel keeping its `BUDGET` heaviest coordinates, unit-normalised. Each scan has equal total input power
(sqrt intensities over their sum), the intact-ion neighbourhood attenuated.
"""

from __future__ import annotations

from functools import lru_cache
from heapq import heappush, heapreplace

import numpy as np
from numba import njit

from casmi.core.chem import parse_adduct

from .spectra import MAX_SCANS

WIDTH = 65536
MAX_TOKENS = 640
BASE = np.array([0, 32768, 49152, 51200, 53248, 61440, 63488, 65280, WIDTH], np.int64)
BUDGET = np.array([128, 128, 100, 100, 16, 48, 96, 24], np.int64)


def fields(units: int) -> dict:
    return {"sp_idx": (np.int32, (units, MAX_TOKENS)), "sp_val": (np.float32, (units, MAX_TOKENS)),
            "u_valid": (np.bool_, (units,))}


@lru_cache(maxsize=4)
def ions(names: tuple[str, ...]) -> np.ndarray:
    """Per adduct id: (charge, neutral mass offset)."""
    out = [parse_adduct(n) for n in names]
    assert all(a is not None and a.n_mol == 1 and a.charge for a in out), "unsupported adduct vocabulary"
    return np.array([(a.charge, a.neutral_mass(0.0)) for a in out], np.float64)


@njit(inline="always")
def _add(occupied, loc, weight, channel, local, w):
    token = BASE[channel] + local
    if weight[token] == 0:
        loc[BASE[channel] + occupied[channel]] = token
        occupied[channel] += 1
    weight[token] += w


@njit(inline="always")
def _fine(mass, first, second, width):
    if mass < first:
        return int(mass * 50 + 0.5)
    if mass < second:
        return first * 50 + int((mass - first) * 10 + 0.5)
    return min(width - 1, first * 50 + (second - first) * 10 + int(mass - second + 0.5))


@njit(cache=True, nogil=True)
def _spectrum(occupied, loc, weight, precursor, adduct, charge, neutral, energy, mz, intensity):
    positive = charge > 0
    z = abs(charge)
    total = 0.0
    for i in range(len(mz)):
        total += intensity[i]
    scale = 1.0 / np.sqrt(total)
    j = k = 0
    for i in range(len(mz)):
        x = mz[i]
        w = np.sqrt(float(intensity[i])) * scale
        if z == 1 and x > precursor - 0.55:
            w *= 0.2
        nominal = min(2047, int(x + 0.5))
        _add(occupied, loc, weight, 0, _fine(x, 500, 1200, 32768), w)
        _add(occupied, loc, weight, 2, nominal, 0.55 * w)
        _add(occupied, loc, weight, 6, min(895, nominal) + (896 if positive else 0), 0.45 * w)
        loss = (precursor - x) * z
        if loss > 0.55:
            _add(occupied, loc, weight, 1, _fine(loss, 250, 600, 16384), 0.85 * w)
            _add(occupied, loc, weight, 3, min(2047, int(loss + 0.5)), 0.45 * w)
        tol = max(0.003, 0.00001 * x)
        while j < len(mz) and mz[j] < x + 1.003355 - tol:
            j += 1
        while k < len(mz) and mz[k] < x + 1.99705 - tol:
            k += 1
        if j < len(mz) and mz[j] <= x + 1.003355 + tol:
            y = min(w, np.sqrt(float(intensity[j])) * scale)
            _add(occupied, loc, weight, 5, min(nominal, 1023), 0.5 * y)
        if k < len(mz) and mz[k] <= x + 1.99705 + tol:
            y = min(w, np.sqrt(float(intensity[k])) * scale)
            _add(occupied, loc, weight, 5, 1024 + min(nominal, 1023), 0.7 * y)
    mass = int(neutral * 10 + 0.5) if neutral < 700 else 7000 + int((neutral - 700) * 2 + 0.5)
    _add(occupied, loc, weight, 4, min(8191, max(0, mass)), 0.32)
    e = 0.0
    n = 0
    for value in energy:
        if value > 0:
            e += value
            n += 1
    fine = 1 + min(19, int(e / n / 5)) if n else 0
    coarse = 1 + min(6, int(e / n / 12)) if n else 0
    _add(occupied, loc, weight, 7, adduct, 0.12)
    _add(occupied, loc, weight, 7, 32 + fine, 0.07)
    _add(occupied, loc, weight, 7, 64 + adduct * 8 + coarse, 0.08)


@njit(cache=True, nogil=True)
def _encode(scans, mz, inten, count, precursor, adduct, ce, has_ce, ions, out_idx, out_val):
    occupied = np.zeros(len(BUDGET), np.int64)
    loc = np.empty(WIDTH, np.int32)
    weight = np.zeros(WIDTH, np.float64)
    energy = np.zeros(1, np.float64)
    for u in range(scans.shape[0]):
        for s in scans[u]:
            if s < 0:
                continue
            a = adduct[s]
            z = int(ions[a, 0])
            neutral = precursor[s] * abs(z) + ions[a, 1]
            energy[0] = ce[s, 1] if has_ce[s] else 0.0
            n = count[s]
            _spectrum(occupied, loc, weight, precursor[s], a, z, neutral, energy, mz[s, :n], inten[s, :n])
        norm = 0.0
        size = 0
        for c in range(len(BUDGET)):
            keep = [(0.0, np.int64(-1)) for _ in range(0)]
            for i in range(occupied[c]):
                token = loc[BASE[c] + i]
                item = (weight[token], -np.int64(token))
                weight[token] = 0.0
                if len(keep) < BUDGET[c]:
                    heappush(keep, item)
                elif item > keep[0]:
                    heapreplace(keep, item)
            occupied[c] = 0
            for w, neg in keep:
                out_idx[u, size] = -neg
                out_val[u, size] = w
                norm += w * w
                size += 1
        inv = 1.0 / np.sqrt(norm) if norm > 0 else 0.0
        for i in range(size):
            out_val[u, i] *= inv
        for i in range(size, out_idx.shape[1]):
            out_idx[u, i] = WIDTH
            out_val[u, i] = 0.0


def fill(spectra, v: dict, scans: np.ndarray) -> dict:
    """Writes the sparse features of units `scans` (pack rows, -1 padded) into views `v`; all units fit."""
    assert scans.shape[1] == MAX_SCANS
    U = v["sp_idx"].shape[0]
    full = np.full((U, MAX_SCANS), -1, np.int32)
    full[: len(scans)] = scans
    _encode(full, spectra.mz, spectra.inten, spectra.count, spectra.precursor, spectra.adduct, spectra.ce,
            spectra.has_ce, ions(tuple(spectra.names)), v["sp_idx"], v["sp_val"])
    v["u_valid"][:] = False
    v["u_valid"][: len(scans)] = True
    return {"fit": np.ones(len(scans), bool)}
