"""Signed precursor likelihood increments on marginal carrier assignments."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse import observed_search_lattice as base

CONTEXT = ("common", "polarity", "mass", "peaks", "replicates", "quality")
BASIS = ("rounded", "center", "wide_pair", "direction")
MASS = tuple(f"{name}_{kind}" for name in CONTEXT for kind in BASIS)
FEATURES = (*MASS, "broad", "broad_direction", "chno_direction", "peak_direction")
SIGNED = tuple(i for i, k in enumerate(FEATURES) if k.endswith("_direction"))
EVEN = tuple(i for i in range(len(FEATURES)) if i not in SIGNED)
WIDTH = len(FEATURES)


@njit(cache=True, inline="always")
def _density(weight, x):
    den = 1 + x * x
    return weight / (den * den * np.sqrt(den))


@njit(cache=True, inline="always")
def _direction(x, center):
    return base._score(x - center) - base._score(x + center)


@njit(cache=True)
def _response(atoms, mass, observed, channels, features):
    """Take the posterior mean of a single calibration field, retaining all modes."""
    total = biased = carrier = isotope = 0.0
    exact = center = pair = signed = broad = tail = chno = apex = 0.0
    positive = channels[0, 1] > 0
    sigma = 0.00008 + observed * 1.05e-6
    shift = observed * 1.75e-6 / sigma
    for j in range(len(channels)):
        r = channels[j]
        element = int(r[4])
        if r[5] and atoms[element] * r[0] + r[7 + element] < r[5]:
            continue
        theoretical = (r[0] * mass + r[3] - r[1] * base.ELECTRON + r[2]) / abs(r[1])
        delta = observed - theoretical
        z = delta / (max(theoretical, 1.0e-9) * 4.0e-6)
        prob = _density(r[6], z)
        total += prob
        if positive:
            biased += _density(r[6], z - 0.4375)
        if r[5]:
            isotope += prob
        elif j:
            carrier += prob
        x = delta / sigma
        u = delta / 0.000065
        left = base._score(x - shift)
        right = base._score(x + shift)
        exact += prob * base._score(u * u)
        center += prob * base._score(x)
        pair += prob * (left + right) * 0.5
        signed += prob * (left - right)
        broad += prob * base._score(z)
        tail += prob * z * base._score(z)
        chno += prob * _direction(x, features[7] / sigma)
        apex += prob * _direction(x, -features[3] / sigma)
    if total <= 0:
        raise ValueError("no carrier likelihood")
    return (
        exact / total,
        center / total,
        pair / total,
        signed / total,
        broad / total,
        tail / total,
        chno / total,
        apex * features[2] / total,
        np.log(biased / total) if positive else 0.0,
        carrier / total,
        isotope / total,
    )


@njit(cache=True, nogil=True)
def _project(channels, off, m, ad, mz, context, formula, mass):
    values = np.zeros((len(mass), WIDTH + 3), np.float32)
    for q in range(len(off) - 1):
        a, b = off[q], off[q + 1]
        if a == b:
            continue
        if m[q] == m[q + 1]:
            raise ValueError("unobserved carrier")
        scale = 1.0 / (m[q + 1] - m[q])
        for s in range(m[q], m[q + 1]):
            k = ad[s]
            carrier = channels[1][channels[0][k] : channels[0][k + 1]]
            pmz = mz[s]
            f = context[s]
            x = (
                1.0,
                np.sign(carrier[0, 1]),
                3.0 * (pmz - 330) / (pmz + 330),
                np.log((f[1] + 8.0) / 128),
                np.log((f[0] + 1.0) / 3.0),
                np.log((1.0 + f[10]) / (1.0 + f[9])) + 2.0,
            )
            for i in range(a, b):
                scores = _response(formula[i], mass[i], pmz, carrier, f)
                for t in range(len(x)):
                    v = scale * x[t]
                    for h in range(4):
                        values[i, t * 4 + h] += v * scores[h]
                for h in range(4, 11):
                    values[i, len(MASS) + h - 4] += scale * scores[h]
    return values


def channels(vocab):
    offsets, values = base.assignments(tuple(vocab))
    table = values.copy()
    table[:, 6] = np.exp(table[:, 6])
    return offsets, table


def project(x, vocab, grid, counts, groups):
    if (
        counts.shape != x.counts.shape
        or np.any(counts < 0)
        or len(groups) != counts.sum()
        or np.any(groups < 0)
        or np.any(groups >= len(grid.mass))
        or x.values.shape != (len(x.mz), 11)
        or x.counts.sum() != len(x.adduct)
        or x.mz.shape != x.adduct.shape
        or np.any(x.adduct < 0)
        or np.any(x.adduct >= len(vocab))
    ):
        raise ValueError("invalid measurement coordinates")
    out = _project(
        channels(vocab),
        np.r_[0, counts.cumsum()],
        np.r_[0, x.counts.cumsum()],
        x.adduct,
        x.mz,
        x.values,
        np.asarray(grid.formula[groups], np.int32),
        np.asarray(grid.mass[groups], np.float64),
    )
    if not np.isfinite(out).all() or np.any(out[:, -2:] < 0) or np.any(out[:, -2:].sum(1) > 1.00001):
        raise ValueError("invalid carrier integration")
    return out
