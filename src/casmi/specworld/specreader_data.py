"""Spectrum units for the fragment-free cross-encoder (SpecReader B).

A unit is up to `SLOTS` acquisitions of one precursor ion (one adduct) read together. Their peaks are merged
across acquisitions into at most `PEAKS` tokens, each carrying its intensity in every acquisition (the
collision-energy breakdown of that ion). Every token is annotated with up to `ANNOTATIONS` subformulas of the
precursor ion formula within tolerance, encoded as a mixed-radix index into the ion formula's composition
lattice so the device can decode exact element counts. The neutral loss of an annotation is the precursor ion
formula minus its counts, so annotation and loss are one lattice point.

No fragment of any candidate is enumerated: annotations depend only on the spectrum and the shared formula,
so every same-formula candidate sees identical spectrum tokens.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numba import njit, prange

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS


def validation_owners(families) -> np.ndarray:
    """The validation split: a 2% hash of the owner's family, so a family never straddles it."""
    return np.asarray([int(hashlib.blake2b(f.encode(), digest_size=4).hexdigest(), 16) % 50 == 0 for f in families])

N_EL = len(ELEMENTS)
H = ELEMENT_INDEX["H"]
SLOTS = 4
PEAKS = 64
ANNOTATIONS = 4
DECOYS = 32
ELECTRON = 0.000548579909
HIGH_RES_PPM = 10.0
HIGH_RES_FLOOR = 0.002
LOW_RES_TOL = 0.3
MIN_RELATIVE = 0.002
# RDBE weights: 1 + C + Si - (H + halogens + Na + K)/2 + (N + P + B + As)/2 (Se, S and O count zero).
_RDBE = np.zeros(N_EL, np.float64)
for _e, _w in (("C", 1), ("Si", 1), ("H", -.5), ("F", -.5), ("Cl", -.5), ("Br", -.5), ("I", -.5), ("Na", -.5),
               ("K", -.5), ("N", .5), ("P", .5), ("B", .5), ("As", .5)):
    _RDBE[ELEMENT_INDEX[_e]] = _w
RDBE_WEIGHTS = _RDBE
MASSES = np.asarray(ELEMENT_MASSES, np.float64)


def radices(ion: np.ndarray) -> np.ndarray:
    """Mixed-radix place values of an ion formula's composition lattice (int64, one per element)."""
    ion = np.asarray(ion, np.int64)
    out = np.ones(ion.shape, np.int64)
    out[..., 1:] = np.cumprod(ion[..., :-1] + 1, axis=-1)
    if (out[..., -1] * (ion[..., -1] + 1) >= 2**62).any():
        raise ValueError("composition lattice exceeds int64")
    return out


def decode(index: np.ndarray, ion: np.ndarray) -> np.ndarray:
    """Element counts of lattice indices (`index` (..., A) against `ion` (..., N_EL))."""
    place = radices(ion)[..., None, :]
    return (index[..., None] // place) % (np.asarray(ion, np.int64)[..., None, :] + 1)


@njit(cache=True)
def _tol(mz, high_res):
    return max(mz * HIGH_RES_PPM * 1e-6, HIGH_RES_FLOOR) if high_res else LOW_RES_TOL


@njit(cache=True)
def _merge(mz, inten, slot, n_slots, tol_hr, out_mz, out_int):
    """Greedy m/z clustering of sorted (mz, intensity, slot) triples; returns the cluster count."""
    order = np.argsort(mz, kind="mergesort")
    n = 0
    start = -1.0
    wsum = 0.0
    msum = 0.0
    for t in range(len(order)):
        i = order[t]
        x = mz[i]
        if n == 0 or x - start > _tol(start, tol_hr):
            if n > 0:
                out_mz[n - 1] = msum / wsum
            n += 1
            start = x
            wsum = 0.0
            msum = 0.0
            for s in range(n_slots):
                out_int[n - 1, s] = 0.0
        w = inten[i] + 1e-9
        wsum += w
        msum += w * x
        if inten[i] > out_int[n - 1, slot[i]]:
            out_int[n - 1, slot[i]] = inten[i]
    if n > 0:
        out_mz[n - 1] = msum / wsum
    return n


@njit(cache=True)
def _heavy_combos(ion):
    """All compositions of the ion's non-hydrogen elements: (counts (C, N_EL) int16, masses (C,))."""
    total = 1
    for e in range(N_EL):
        if e != H:
            total *= ion[e] + 1
    counts = np.zeros((total, N_EL), np.int16)
    masses = np.zeros(total, np.float64)
    cur = np.zeros(N_EL, np.int64)
    for c in range(total):
        m = 0.0
        for e in range(N_EL):
            counts[c, e] = cur[e]
            m += cur[e] * MASSES[e]
        masses[c] = m
        for e in range(N_EL):  # odometer over heavy elements
            if e == H:
                continue
            cur[e] += 1
            if cur[e] <= ion[e]:
                break
            cur[e] = 0
    return counts, masses


@njit(cache=True)
def _annotate(peak_mz, n_peaks, ion, charge, high_res, combos, cmass, place, ann_idx, ann_err, ann_n):
    """Up to ANNOTATIONS nearest exact subformulas per peak; returns nothing (fills outputs)."""
    mh = MASSES[H]
    for p in range(n_peaks):
        x = peak_mz[p]
        tol = _tol(x, high_res)
        best = np.full(ANNOTATIONS, 1e18)
        bidx = np.full(ANNOTATIONS, -1, np.int64)
        count = 0
        neutral = x + charge * ELECTRON
        for c in range(len(cmass)):
            rest = neutral - cmass[c]
            if rest < -tol:
                continue
            h = int(np.floor(rest / mh + 0.5))
            for hh in (h - 1, h, h + 1):
                if hh < 0 or hh > ion[H]:
                    continue
                err = cmass[c] + hh * mh - neutral
                if abs(err) > tol:
                    continue
                rdbe = 1.0
                for e in range(N_EL):
                    v = hh if e == H else combos[c, e]
                    rdbe += RDBE_WEIGHTS[e] * v
                if rdbe < -0.5:
                    continue
                count += 1
                a = abs(err)
                if a < best[ANNOTATIONS - 1]:
                    j = ANNOTATIONS - 1
                    while j > 0 and best[j - 1] > a:
                        best[j] = best[j - 1]
                        bidx[j] = bidx[j - 1]
                        ann_err[p, j] = ann_err[p, j - 1]
                        j -= 1
                    best[j] = a
                    idx = hh * place[H]
                    for e in range(N_EL):
                        if e != H:
                            idx += combos[c, e] * place[e]
                    bidx[j] = idx
                    ann_err[p, j] = err / x * 1e6
        for j in range(ANNOTATIONS):
            ann_idx[p, j] = bidx[j]
        ann_n[p] = min(count, 255)


@njit(cache=True)
def _decoys(peak_mz_all, n_all, pmz, ion, charge, high_res, combos, cmass, place, rng_seed, out_mz, out_idx):
    """DECOYS random lattice ions (RDBE >= -1/2, 40 Da..precursor) matching no observed peak."""
    np.random.seed(rng_seed)
    mh = MASSES[H]
    filled = 0
    tries = 0
    lo = min(40.0, pmz * 0.5)
    while filled < DECOYS and tries < DECOYS * 64:
        tries += 1
        c = np.random.randint(len(cmass))
        hh = np.random.randint(ion[H] + 1)
        rdbe = 1.0
        for e in range(N_EL):
            rdbe += RDBE_WEIGHTS[e] * (hh if e == H else combos[c, e])
        if rdbe < -0.5:
            continue
        m = cmass[c] + hh * mh - charge * ELECTRON
        if m < lo or m > pmz + 0.5:
            continue
        # observed peaks are sorted: binary search for a neighbour within tolerance
        tol = _tol(m, high_res)
        j = np.searchsorted(peak_mz_all[:n_all], m)
        hit = (j < n_all and abs(peak_mz_all[j] - m) <= tol) or (j > 0 and abs(peak_mz_all[j - 1] - m) <= tol)
        if hit:
            continue
        idx = hh * place[H]
        for e in range(N_EL):
            if e != H:
                idx += combos[c, e] * place[e]
        out_mz[filled] = m
        out_idx[filled] = idx
        filled += 1
    for k in range(filled, DECOYS):
        out_idx[k] = -1
        out_mz[k] = 0.0


@njit(cache=True)
def _build_unit(raw_off, raw_mz, raw_int, scans, pmz, ion, charge, high_res, combos, cmass, place, seed,
                o_mz, o_int, o_aidx, o_aerr, o_an, o_dmz, o_didx):
    n_s = len(scans)
    total = 0
    for s in range(n_s):
        total += raw_off[scans[s] + 1] - raw_off[scans[s]]
    mz = np.empty(total, np.float64)
    it = np.empty(total, np.float64)
    sl = np.empty(total, np.int64)
    k = 0
    for s in range(n_s):
        a, b = raw_off[scans[s]], raw_off[scans[s] + 1]
        top = 0.0
        for i in range(a, b):
            if raw_mz[i] <= pmz + 1.0 and raw_int[i] > top:
                top = raw_int[i]
        if top <= 0:
            continue
        for i in range(a, b):
            if raw_mz[i] <= pmz + 1.0 and raw_int[i] >= MIN_RELATIVE * top:
                mz[k] = raw_mz[i]
                it[k] = raw_int[i] / top
                sl[k] = s
                k += 1
    c_mz = np.empty(max(k, 1), np.float64)
    c_int = np.zeros((max(k, 1), SLOTS), np.float64)
    n = _merge(mz[:k], it[:k], sl[:k], SLOTS, high_res, c_mz, c_int)
    if n == 0:
        for j in range(DECOYS):
            o_didx[j] = -1
        return 0
    score = np.empty(n)
    for i in range(n):
        mx = 0.0
        sm = 0.0
        for s in range(SLOTS):
            mx = max(mx, c_int[i, s])
            sm += c_int[i, s]
        score[i] = mx + 1e-3 * sm
    keep = np.argsort(-score, kind="mergesort")[:PEAKS]
    keep = np.sort(keep)  # m/z order
    m = len(keep)
    sel_mz = np.empty(m)
    for i in range(m):
        sel_mz[i] = c_mz[keep[i]]
        o_mz[i] = c_mz[keep[i]]
        for s in range(SLOTS):
            o_int[i, s] = c_int[keep[i], s]
    _annotate(sel_mz, m, ion, charge, high_res, combos, cmass, place, o_aidx, o_aerr, o_an)
    _decoys(c_mz[:n], n, pmz, ion, charge, high_res, combos, cmass, place, seed, o_dmz, o_didx)
    return m


@njit(cache=True, parallel=True)
def build_units(raw_off, raw_mz, raw_int, unit_off, unit_scans, unit_pmz, unit_ion, unit_charge, unit_hr,
                ion_group, group_first, seeds):
    """Build every unit. Units sharing an ion formula (`ion_group`, sorted, `group_first` offsets) share one
    heavy-composition enumeration. Returns the per-unit arrays."""
    n_u = len(unit_pmz)
    o_mz = np.zeros((n_u, PEAKS), np.float64)
    o_int = np.zeros((n_u, PEAKS, SLOTS), np.float32)
    o_aidx = np.full((n_u, PEAKS, ANNOTATIONS), -1, np.int64)
    o_aerr = np.zeros((n_u, PEAKS, ANNOTATIONS), np.float32)
    o_an = np.zeros((n_u, PEAKS), np.uint8)
    o_dmz = np.zeros((n_u, DECOYS), np.float64)
    o_didx = np.full((n_u, DECOYS), -1, np.int64)
    o_np = np.zeros(n_u, np.int32)
    n_g = len(group_first) - 1
    for g in prange(n_g):
        u0, u1 = group_first[g], group_first[g + 1]
        ion = unit_ion[u0].astype(np.int64)
        combos, cmass = _heavy_combos(ion)
        place = np.ones(N_EL, np.int64)
        for e in range(1, N_EL):
            place[e] = place[e - 1] * (ion[e - 1] + 1)
        for u in range(u0, u1):
            sc = unit_scans[unit_off[u]:unit_off[u + 1]]
            ann_err = np.zeros((PEAKS, ANNOTATIONS), np.float64)
            o_np[u] = _build_unit(raw_off, raw_mz, raw_int, sc, unit_pmz[u], ion, unit_charge[u], unit_hr[u],
                                  combos, cmass, place, seeds[u], o_mz[u], o_int[u], o_aidx[u], ann_err,
                                  o_an[u], o_dmz[u], o_didx[u])
            for p in range(PEAKS):
                for j in range(ANNOTATIONS):
                    o_aerr[u, p, j] = ann_err[p, j]
    return o_mz, o_int, o_aidx, o_aerr, o_an, o_dmz, o_didx, o_np


def ion_formula(neutral: np.ndarray, adduct) -> np.ndarray | None:
    """Precursor ion composition (int16, N_EL) of `neutral` under a parsed `casmi.chem.Adduct`, or None."""
    if adduct is None or abs(adduct.charge) != 1:
        return None
    ion = np.asarray(neutral, np.int64) * adduct.n_mol
    for element, count in adduct.delta:
        if element not in ELEMENT_INDEX:
            return None
        ion[ELEMENT_INDEX[element]] += count
    if (ion < 0).any() or ion.max() > 32000:
        return None
    return ion.astype(np.int16)


def lattice_size(ion: np.ndarray) -> int:
    return int(np.prod(np.asarray(ion, np.int64) + 1))


def split_acquisitions(scans: np.ndarray, ce: np.ndarray, slots: int = SLOTS) -> list[np.ndarray]:
    """Split one ion's acquisitions into units of at most `slots`, each spanning the collision-energy range."""
    order = np.lexsort((np.asarray(scans), np.nan_to_num(np.asarray(ce, np.float64), nan=-1.0)))
    n_units = -(-len(order) // slots)
    return [np.asarray(scans)[order[u::n_units]] for u in range(n_units)]
