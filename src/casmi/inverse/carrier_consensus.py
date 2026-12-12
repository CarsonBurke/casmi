"""Infer one measurement regime jointly across chemically distinct carriers.

The released structure prior averages over unique acquisition masses. Here an
independent likelihood is paid by each carrier, including alternate hypotheses
on that carrier. Repeated energies at one mass are never extra measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

from casmi import chem
from casmi.inverse import observed_regime
from casmi.physics import precursor_iso_ppm as isotope

ARMS = ("original", "shift", "mixture", "independent", "joint", "reflected", "rare", "extra")
MODES = ("stationary", "calibrated", "rounded", "narrow")
# 1% diffuse contamination over a region of 1,000,000 ppm.
FLOOR = 1e-8
ODDS = np.exp(-6.0)
ISOTOPES = (
    ("C", 1, isotope.DM_C13),
    ("C", 2, isotope.DM_C13_2),
    ("H", 1, isotope.DM_H2),
    ("N", 1, isotope.DM_N15),
    ("O", 1, isotope.DM_O17),
    ("O", 1, isotope.DM_O18),
    ("S", 1, isotope.DM_S33),
    ("S", 1, isotope.DM_S34),
    ("Cl", 1, isotope.DM_CL37),
    ("Br", 1, isotope.DM_BR81),
)
ELEMENTS = np.array([chem.ELEMENT_INDEX[name] for name, _, _ in ISOTOPES], np.int32)
REQUIRED = np.array([k for _, k, _ in ISOTOPES], np.int32)
HEAVY = np.array([shift for _, _, shift in ISOTOPES])
ELECTRON = chem.ELECTRON


@dataclass(frozen=True, slots=True)
class Measurements:
    counts: np.ndarray
    adduct: np.ndarray
    mz: np.ndarray
    # Observed minus true in Da, corresponding spread, weight within carrier.
    correction: np.ndarray
    spread: np.ndarray
    weight: np.ndarray
    frequency: np.ndarray
    support: np.ndarray
    known: int
    names: tuple[str, ...]

    @property
    def owner(self):
        return np.repeat(np.arange(len(self.counts)), self.counts)

    @property
    def common(self):
        return self.adduct < self.known


def _ion(name):
    adduct = chem.parse_adduct(name)
    if adduct is None or not adduct.charge or adduct.n_mol < 1:
        raise ValueError("invalid carrier")
    return adduct.n_mol, adduct.charge, adduct.delta


def observed(batch, counts, known, ticks):
    """Align all measured masses, leaving unsupported scans at zero shift.

    Known means the original acquisition vocabulary. Omitted peaks with no
    metadata regression carry NaN in ticks. Neither condition deletes a mass.
    """
    n = len(counts)
    names = tuple(batch._vocab)
    m = np.asarray(counts)
    ad = np.asarray(batch.adduct_id)
    mass = np.asarray(batch.precursor_mz, np.float64)
    if (
        m.ndim != 1
        or m.dtype.kind not in "iu"
        or (m < 0).any()
        or not m.any()
        or not np.array_equal(np.diff(batch.owner_offsets), m[m > 0])
        or not 0 < known <= len(names)
        or len(set(names)) != len(names)
        or ad.ndim != 1
        or ad.dtype.kind not in "iu"
        or ad.shape != mass.shape
        or (ad < 0).any()
        or (ad >= len(names)).any()
        or len(ad) != m.sum()
        or not np.isfinite(mass).all()
        or (mass <= 0).any()
    ):
        raise ValueError("invalid raw carrier observations")
    q = np.repeat(np.arange(n), m)
    primary = ad < known
    if ticks.shape != (int(primary.sum()),) or np.isinf(ticks).any():
        raise ValueError("invalid metadata regression axis")
    shift = np.zeros(len(ad))
    shift[primary] = np.nan_to_num(ticks.astype(np.float64), nan=0) * 1e-5
    valid = np.zeros(len(ad), np.int32)
    valid[primary] = np.isfinite(ticks)
    order = np.lexsort((mass, ad, q))
    who, carrier, mz = q[order], ad[order], mass[order]
    first = np.flatnonzero(np.r_[True, (np.diff(who) != 0) | (np.diff(carrier) != 0) | (np.diff(mz) != 0)])
    owner = who[first]
    adduct = carrier[first]
    size = np.diff(np.r_[first, len(q)])
    center = np.add.reduceat(shift[order], first) / size
    spread = np.sqrt(np.add.reduceat((shift[order] - np.repeat(center, size)) ** 2, first) / size)
    canonical = [_ion(name) for name in names]
    # Alias spellings of one physical ion must not buy a second vote.
    ident = np.array([canonical.index(k) for k in canonical])[adduct]
    code = owner * len(names) + ident
    _, back, pairs = np.unique(code, return_inverse=True, return_counts=True)
    weight = 1.0 / pairs[back.ravel()]
    if np.isin(code[adduct >= known], code[adduct < known]).any():
        raise ValueError("supplement repeats a known carrier")
    return Measurements(
        np.bincount(owner, minlength=n),
        adduct.astype(np.int32),
        mz[first],
        center,
        spread,
        weight,
        size,
        np.add.reduceat(valid[order], first),
        known,
        names,
    )


@lru_cache(maxsize=4)
def candidates(names, known):
    """Legal reassignment axes use only fixed vocabulary and current declaration.

    The observed vocabulary of unrelated owners cannot affect a prediction.
    Include the dimer analogue of each singly charged carrier. Give all distinct
    replacements of matching polarity the same prior, regardless of elements.
    """
    ions = [_ion(name) for name in names]
    choices = dict.fromkeys([*ions[:known], _ion("[M]+"), _ion("[M]-")])
    for n, charge, delta in tuple(choices):
        if n == 1 and abs(charge) == 1:
            choices[2, charge, delta] = None
    rows = []
    off = [0]
    for original in ions:
        alternatives = [k for k in choices if k != original and k[1] * original[1] > 0]
        for j, (n, z, d) in enumerate((original, *alternatives)):
            weight = (ODDS / len(alternatives) if j else 1.0) / (1 + ODDS * bool(alternatives))
            delta = chem.formula_vector(dict(d))
            rows.append((n, z, chem.formula_mass(dict(d)), weight, *delta))
        off.append(len(rows))
    return np.asarray(off, np.int64), np.asarray(rows, np.float64)


@njit(cache=True, inline="always")
def _density(error, sigma):
    x = error / (2 * sigma)
    base = 1 + x * x
    return 1.0 / (base * base * np.sqrt(base))


@njit(cache=True, inline="always")
def _add(out, observed, calculated, shift, narrow, weight, invert):
    """Student likelihood densities in inverse ppm. Keep the old 2 ppm units."""
    predicted = max(1e-9, calculated)
    scale = 2e-6 * predicted
    error = observed - predicted
    broad = 0.1875 * weight
    conversion = 0.375e-6 * observed * weight
    out[0] += broad * _density(error, scale)
    out[1] += broad * _density(error - shift, scale)
    out[2] += conversion * _density(error, 0.000065) / 0.000065
    out[3] += conversion * _density(error - shift, narrow) / narrow
    if invert:
        out[4] += broad * _density(error + shift, scale)
        out[5] += conversion * _density(error + shift, narrow) / narrow


@njit(cache=True, inline="always")
def _legacy(out, mass, atoms, observed, shift, narrow, rows):
    out[:] = 0.0
    total = 0.0
    for row in rows:
        k = int(row[4])
        if row[5] and atoms[k] * row[0] + row[7 + k] < row[5]:
            continue
        theoretical = (row[0] * mass + row[3] - row[1] * ELECTRON) / abs(row[1]) + row[2] / abs(row[1])
        _add(out, observed, theoretical, shift, narrow, row[6], True)
        total += row[6]
    for k in range(6):
        out[k] /= total


@njit(cache=True, inline="always")
def _broad(out, mass, atoms, observed, shift, narrow, rows):
    out[:] = 0.0
    for row in rows:
        n, z, delta, weight = row[0], row[1], row[2], row[3]
        valid = True
        for k in range(16):
            if n * atoms[k] + row[4 + k] < 0:
                valid = False
                break
        if not valid:
            continue
        nominal = (n * mass + delta - z * ELECTRON) / abs(z)
        if nominal <= 0:
            continue
        support = 0
        for j in range(len(HEAVY)):
            k = ELEMENTS[j]
            if n * atoms[k] + row[4 + k] >= REQUIRED[j]:
                support += 1
        if support:
            weight /= 1 + ODDS
            for j in range(len(HEAVY)):
                k = ELEMENTS[j]
                if n * atoms[k] + row[4 + k] >= REQUIRED[j]:
                    _add(
                        out,
                        observed,
                        nominal + HEAVY[j] / abs(z),
                        shift,
                        narrow,
                        weight * ODDS / support,
                        False,
                    )
        _add(out, observed, nominal, shift, narrow, weight, False)


@njit(cache=True, inline="always")
def _mix(row):
    top = max(row[0], row[1], row[2], row[3])
    total = 0.0
    for j in range(4):
        total += np.exp(row[j] - top)
    return top + np.log(total / 4)


@njit(cache=True, nogil=True)
def _apply(legacy, extended, offsets, atoms, mass, off, known, ion, pmz, shifts, spread, factor):
    scores = np.zeros((len(mass), 8), np.float64)
    mode = np.zeros((len(mass), 4), np.float32)
    p = np.empty(6)
    work = np.empty((4, 4), np.float64)
    for owner in range(len(offsets) - 1):
        for i in range(offsets[owner], offsets[owner + 1]):
            work[:, :] = 0.0
            measured = 0
            for j in range(off[owner], off[owner + 1]):
                a = ion[j]
                narrow = np.hypot(0.00008 + 0.55e-6 * pmz[j], spread[j])
                if a < known:
                    rows = legacy[1][legacy[0][a] : legacy[0][a + 1]]
                    _legacy(p, mass[i], atoms[i], pmz[j], shifts[j], narrow, rows)
                    measured += 1
                    scores[i, 0] += np.log(p[0])
                    scores[i, 1] += np.log(p[1])
                    marginal = np.log(FLOOR + (p[0] + p[1] + p[2] + p[3]) / 4)
                    scores[i, 2] += marginal
                    scores[i, 3] += marginal * factor[j]
                    for k in range(4):
                        work[0, k] += factor[j] * np.log(p[k] + FLOOR)
                        reverse = 4 if k == 1 else (5 if k == 3 else k)
                        work[1, k] += factor[j] * np.log(p[reverse] + FLOOR)
                choices = extended[1][extended[0][a] : extended[0][a + 1]]
                _broad(p, mass[i], atoms[i], pmz[j], shifts[j], narrow, choices)
                for k in range(4):
                    v = factor[j] * np.log(p[k] + FLOOR)
                    if a < known:
                        work[2, k] += v
                    work[3, k] += v
            if not measured:
                raise ValueError("route without observed declaration")
            for k in range(3):
                scores[i, k] /= measured
            for k in range(4):
                scores[i, k + 4] = _mix(work[k])
            for k in range(4):
                mode[i, k] = 0.25 * np.exp(work[0, k] - scores[i, 4])
    return scores, mode


def evaluate(measures, counts, formulas, mass):
    """Return per-route log likelihoods and joint acquisition-mode posterior."""
    if (
        counts.shape != measures.counts.shape
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or counts.sum() != len(mass)
        or mass.ndim != 1
        or not np.isfinite(mass).all()
        or formulas.shape != (len(mass), 16)
        or (formulas < 0).any()
        or formulas.dtype.kind not in "iu"
    ):
        raise ValueError("wrong composition positions")
    out, posterior = _apply(
        observed_regime.channels(measures.names),
        candidates(measures.names, measures.known),
        np.r_[0, counts.cumsum()],
        formulas,
        mass,
        np.r_[0, measures.counts.cumsum()],
        measures.known,
        measures.adduct,
        measures.mz,
        measures.correction,
        measures.spread,
        measures.weight,
    )
    if (
        out.shape != (len(mass), len(ARMS))
        or not np.isfinite(out).all()
        or not np.allclose(posterior.sum(1), 1.0, atol=2e-7, rtol=0)
    ):
        raise ValueError("nonfinite likelihood or invalid mixture")
    return out, posterior
