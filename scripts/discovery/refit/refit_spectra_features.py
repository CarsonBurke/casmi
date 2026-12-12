"""Owner-local sparse inverse features. No trainable corpus statistics or structure labels."""

from __future__ import annotations

from functools import lru_cache
from heapq import heappush, heapreplace

import numpy as np
from numba import njit

from casmi.chem import parse_adduct
from scripts.discovery.panel_spectra import TrainingBatch

WIDTH = 65536
MAX_TOKENS = 640
# Fine fragment and loss, nominal fragment and loss, precursor neutral mass,
# observed M+1/M+2 pairs, polarity-specific fragments and acquisition context.
BASE = np.array([0, 32768, 49152, 51200, 53248, 61440, 63488, 65280, WIDTH], np.int64)
BUDGET = np.array([128, 128, 100, 100, 16, 48, 96, 24], np.int64)


@lru_cache(maxsize=1)
def _adducts(names: tuple[str, ...]) -> np.ndarray:
    ions = [parse_adduct(name) for name in names]
    if not 1 <= len(ions) <= 24 or any(a is None or a.n_mol != 1 or not a.charge for a in ions):
        raise ValueError("unsupported physical adduct vocabulary")
    return np.array([(a.charge, a.neutral_mass(0.0)) for a in ions], dtype=np.float64)


@njit(inline="always")
def _add(occupancy, offsets, accum, channel, local, weight):
    token = BASE[channel] + local
    if accum[token] == 0:
        offsets[BASE[channel] + occupancy[channel]] = token
        occupancy[channel] += 1
    accum[token] += weight


@njit(inline="always")
def _fine(mass, first, second, width):
    if mass < first:
        return int(mass * 50 + 0.5)
    if mass < second:
        return first * 50 + int((mass - first) * 10 + 0.5)
    return min(width - 1, first * 50 + (second - first) * 10 + int(mass - second + 0.5))


@njit(cache=True)
def _spectrum(state, precursor, adduct, charge, neutral, energy, mz, intensity):
    """Equal total input power per scan, with attenuated intact-ion neighbourhood."""
    occupied, loc, weight = state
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
        # Hypothesis that precursor and fragment retain the same charge.
        loss = (precursor - x) * z
        if loss > 0.55:
            _add(occupied, loc, weight, 1, _fine(loss, 250, 600, 16384), 0.85 * w)
            _add(occupied, loc, weight, 3, min(2047, int(loss + 0.5)), 0.45 * w)
        # Singly charged isotope spacings. Two monotone cursors avoid all-pairs work.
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


@njit(cache=True)
def _encode(groups, peak_off, mz, intensity, pmz, adduct, ce, ions):
    occupied = np.zeros(len(BUDGET), np.int64)
    loc = np.empty(WIDTH, np.int32)
    weight = np.zeros(WIDTH, np.float64)
    state = occupied, loc, weight
    ptr = np.empty(len(groups), np.int64)
    idx = np.empty((len(groups) - 1) * MAX_TOKENS, np.int32)
    val = np.empty(len(idx), np.float32)
    size = 0
    ptr[0] = 0
    for owner in range(len(groups) - 1):
        for s in range(groups[owner], groups[owner + 1]):
            lo, hi = peak_off[s], peak_off[s + 1]
            a = adduct[s]
            z = int(ions[a, 0])
            neutral = pmz[s] * abs(z) + ions[a, 1]
            _spectrum(state, pmz[s], a, z, neutral, ce[s], mz[lo:hi], intensity[lo:hi])
        # Sparse reset. Keep the strongest entries, then the lowest bin on ties.
        norm = 0.0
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
            ordered = [(-neg, w) for w, neg in keep]
            ordered.sort()
            for token, w in ordered:
                idx[size] = token
                val[size] = w
                norm += w * w
                size += 1
        for i in range(ptr[owner], size):
            val[i] /= np.sqrt(norm)
        ptr[owner + 1] = size
    return ptr, idx[:size], val[:size]


def encode(batch: TrainingBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return CSR arrays in the TrainingBatch owner order."""
    ions = _adducts(batch._vocab)
    if not (
        len(batch.mz) == len(batch.intensity) == batch.peak_off[-1]
        and len(batch.peak_off) == len(batch) + 1
        and batch.owner_offsets[0] == batch.peak_off[0] == 0
        and batch.owner_offsets[-1] == len(batch)
        and len(batch.precursor_mz) == len(batch.adduct_id) == len(batch.ce) == len(batch)
        and (np.diff(batch.owner_offsets) > 0).all()
        and (np.diff(batch.peak_off) > 0).all()
        and batch.adduct_id.min() >= 0
        and batch.adduct_id.max() < len(ions)
    ):
        raise ValueError("invalid scan grouping")
    return _encode(
        batch.owner_offsets,
        batch.peak_off,
        batch.mz,
        batch.intensity,
        batch.precursor_mz,
        batch.adduct_id,
        batch.ce,
        ions,
    )
