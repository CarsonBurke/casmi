"""Product-precursor windows and one-to-one lower-ladder spectral matches."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from casmi.chem import Adduct, formula_mass, parse_adduct, parse_formula
from casmi.spectra import SpectrumStore

PPM = 15.e-6
LOSS_MASSES = np.array([formula_mass(parse_formula(s)) for s in
                        ("C6H10O5", "C5H8O4", "C6H10O4", "C6H8O6", "C2H2O", "C3H2O3")])
HITS = 5


@lru_cache(maxsize=512)
def single_adduct(name: str) -> Adduct | None:
    ion = parse_adduct(name)
    return ion if ion and ion.n_mol == 1 and abs(ion.charge) == 1 else None


def observed_products(mz: np.ndarray, intensity: np.ndarray, precursor: float) -> np.ndarray:
    mask = (mz >= 120.) & (mz <= precursor - 14.) & np.isfinite(intensity) & (intensity > 0.)
    eligible = np.flatnonzero(mask)
    rank = eligible[np.lexsort((mz[eligible], -intensity[eligible]))]
    ordinary, residual = rank[:12], rank[12:]
    flagged = (np.abs(precursor - mz[residual, None] - LOSS_MASSES) <= .015).any(axis=1)
    return np.r_[ordinary, residual[flagged][:3]]


@njit(cache=True, nogil=True)
def ladder(mz: np.ndarray, intensity: np.ndarray, upper: float) -> tuple[np.ndarray, np.ndarray]:
    keep = (mz >= 50.) & (mz <= upper) & (intensity > 0.) & np.isfinite(intensity)
    x, y = mz[keep], intensity[keep]
    if len(x) > 1 and np.any(x[1:] < x[:-1]):
        order = np.argsort(x)
        x, y = x[order], y[order]
    return x, y


@njit(cache=True, nogil=True)
def containment(qm: np.ndarray, qi: np.ndarray, rm: np.ndarray, ri: np.ndarray) -> tuple[int, float, float]:
    """Greedy ascending-mass, one-to-one cosine and reference intensity coverage."""
    a = b = count = 0
    dot = ref = 0.
    while a < len(qm) and b < len(rm):
        tol = max(.002, 20.e-6 * rm[b])
        gap = qm[a] - rm[b]
        if gap < -tol:
            a += 1
        elif gap > tol:
            b += 1
        else:
            count += 1
            dot += np.sqrt(qi[a]) * np.sqrt(ri[b])
            ref += ri[b]
            a += 1
            b += 1
    if not count:
        return 0, 0., 0.
    qsum, rsum = float(qi.sum()), float(ri.sum())
    return count, min(1., dot / np.sqrt(qsum * rsum)), min(1., ref / rsum)


@njit(cache=True, nogil=True)
def compare_window(qm, qi, mz, intensity, off, pmz, refs):
    matches = np.zeros((len(refs), 3), dtype=np.float32)
    for i, row in enumerate(refs):
        start, stop = off[row], off[row + 1]
        rm, ri = ladder(mz[start:stop], intensity[start:stop], pmz[row] - 1.)
        if len(rm) >= 3:
            count, cos, tic = containment(qm, qi, rm, ri)
            matches[i, 0] = count
            matches[i, 1] = cos
            matches[i, 2] = tic
    return matches


def shifted_pairs(query: np.ndarray, reference: np.ndarray, anchor: float, precursor: float) -> int:
    """Count matching donor products with a distinct observed upper-mass partner."""
    expected = reference + precursor - anchor
    tol = np.maximum(.002, 20.e-6 * expected)
    low_ok = expected > anchor + 1.
    high_ok = expected < precursor - 1.
    if not len(query) or not len(reference):
        return 0
    upper = expected[low_ok & high_ok]
    utol = tol[low_ok & high_ok]
    ref = reference[low_ok & high_ok]
    upper_index = np.searchsorted(query, upper - utol)
    direct_tol = np.maximum(.002, 20.e-6 * ref)
    lower_index = np.searchsorted(query, ref - direct_tol)
    upper_match = (upper_index < len(query)) & (query[upper_index.clip(max=len(query) - 1)] <= upper + utol)
    lower_match = (lower_index < len(query)) & (query[lower_index.clip(max=len(query) - 1)] <= ref + direct_tol)
    return int(np.unique(upper_index[upper_match & lower_match]).size)


@dataclass(frozen=True)
class Hit:
    score: float
    scan: int
    donor_scan: int
    mol: int
    key: str
    mz_product: float
    mz_parent: float
    neutral_loss: float
    matches: int
    cosine: float
    matched_tic: float


class LibrarySearch:
    def __init__(self, store: SpectrumStore, scans: np.ndarray, owners: dict[int, dict]):
        self.store = store
        self.owners = owners
        charge = store.adducts.charge[store.adduct_id[scans]]
        self.index = {}
        for mode in (-1, 1):
            group = scans[charge == mode]
            sorted_ = group[np.argsort(store.precursor_mz[group], kind="stable")]
            self.index[mode] = store.precursor_mz[sorted_], sorted_
        self.windows = self.comparisons = self.anchors = self.eligible_scans = 0

    def best(self, current: dict[str, Hit], refs: np.ndarray, scores: np.ndarray, ranks: np.ndarray,
             measures: np.ndarray, ion: Adduct, scan: int, precursor: float, anchor: float) -> None:
        donors = self.store
        for i in ranks:
            if scores[i] <= 0.:
                break
            ref = int(refs[i])
            mol = int(donors.mol_id[ref])
            k = self.owners[mol]["key"]
            score = float(scores[i])
            old = current.get(k)
            if old is not None and (-old.score, old.donor_scan, old.scan) <= (-score, ref, scan):
                continue
            ref_ion = single_adduct(donors.adducts.names[donors.adduct_id[ref]])
            loss = ion.neutral_mass(precursor) - ref_ion.neutral_mass(anchor)
            n, cos, tic = measures[i]
            current[k] = Hit(score, scan, ref, mol, k, anchor, precursor, loss, int(n), float(cos), float(tic))

    def search_scan(self, query: SpectrumStore, scan: int) -> tuple[list[Hit], list[Hit]]:
        precursor = float(query.precursor_mz[scan])
        a = query.adduct_id[scan]
        ion = single_adduct(query.adducts.names[a]) if a >= 0 else None
        if ion is None or not query.high_res[scan] or not np.isfinite(precursor):
            return [], []
        self.eligible_scans += 1
        qm, qi = query.peaks(scan)
        products = observed_products(qm, qi, precursor)
        self.anchors += len(products)
        mass, scans = self.index[ion.charge]
        donors = self.store
        spectral: dict[str, Hit] = {}
        controls: dict[str, Hit] = {}
        for j in products:
            anchor = float(qm[j])
            start, stop = np.searchsorted(mass, [anchor * (1. - PPM), anchor * (1. + PPM)])
            if start >= stop:
                continue
            self.windows += 1
            refs = scans[start:stop]
            shape_mz, shape_intensity = ladder(qm, qi, anchor - 1.)
            measured = compare_window(shape_mz, shape_intensity, donors.mz, donors.intensity, donors.peak_off,
                                      donors.precursor_mz, refs)
            self.comparisons += len(refs)
            count, cosine, tic = measured.T
            bright = float(qi[j] / qi[products[0]])
            independent = np.where((count >= 3) & (cosine >= .35) & (tic >= .45),
                                   cosine * np.sqrt(tic) * np.minimum(1., count / 5.)
                                   * (.75 + .25 * np.sqrt(bright)), 0.)
            ppm = np.abs(mass[start:stop] - anchor) / anchor / PPM
            naive = bright / (1. + ppm)
            for best, score in ((spectral, independent), (controls, naive)):
                order = np.lexsort((refs, -score))
                self.best(best, refs, score, order, measured, ion, scan, precursor, anchor)
        return top_keys(spectral.values()), top_keys(controls.values())

    def shift(self, query: SpectrumStore, hit: Hit) -> int:
        qm, qi = query.peaks(hit.scan)
        rm, ri = self.store.peaks(hit.donor_scan)
        query_ions, _ = ladder(qm, qi, hit.mz_parent - 1.)
        donor_ions, _ = ladder(rm, ri, self.store.precursor_mz[hit.donor_scan] - 1.)
        return shifted_pairs(query_ions, donor_ions, hit.mz_product, hit.mz_parent)


def top_keys(hits) -> list[Hit]:
    best = {}
    for hit in sorted(hits, key=lambda h: (-h.score, h.donor_scan, h.scan, h.key)):
        best.setdefault(hit.key, hit)
        if len(best) == HITS:
            break
    return list(best.values())
