"""Bounded quantized precursor search for arbitrary elemental count vectors.

Use unrounded weighted calibration and skip distant modes only to certify
losers. Every winner is scored through the same quantized field as catalogue
and generated candidates. Computation and memory are bounded by block size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi.e2s import isomers
from casmi.inverse import observed_acquisition as signed
from casmi.inverse import universal_composition as lattice

DEPTH = 128
ARMS = ("mass", "signed", "chemical")
TAU = 32.0
MARGIN = TAU * 4e-6
BLOCK = 98304
LOG2 = math.log(2.0)
VALENCE = lattice.VALENCE


@dataclass(slots=True)
class Receipt:
    vectors: np.ndarray
    terms: np.ndarray
    exact: int
    checked: int
    error: float
    masses_s: float
    screening_s: float
    exact_s: float


def parity(ad, vocab):
    bad = np.zeros(2, np.float64)
    for key in ad:
        ion = lattice.chem.parse_adduct(vocab[key])
        correction = sum(VALENCE[lattice.chem.ELEMENT_INDEX[e]] * n for e, n in ion.delta) - ion.charge
        bad[0] += correction % 2
        bad[1] += (correction + ion.n_mol) % 2
    return bad * (2 * LOG2 / len(ad))


@njit(cache=True, nogil=True)
def chemical(v, mass, penalty):
    out = np.empty(len(v))
    for i, m in enumerate(mass):
        c, h, n, o = v[i, 0], v[i, 1], v[i, 2], v[i, 3]
        sigma = (h - 1.5 * c) / (0.6 * c)
        prior = (
            math.log1p(sigma * sigma)
            + n * math.log1p(1.0 / (1.0 + m / 180.0))
            + o * math.log1p(1.0 / (1.0 + m / 80.0))
        )
        odd = h + n
        cost = 0
        for k in range(12):
            a = v[i, k + 4]
            if a > 0:
                cost += lattice.FIRST[k] + lattice.NEXT[k] * (a - 1)
                odd += a * VALENCE[k + 4]
        out[i] = -(prior + cost * (LOG2 / 12.0) + penalty[odd % 2])
    return out


def envelope(x, ptr, params, weights):
    """Per-observation coefficients and a uniform bound including field rounding.

    Each retained unquantized response is a weighted mean over observations,
    carriers and isotope branches. For an omitted mode |z|>TAU, with z measured
    relative to theoretical m/z, |observed-theoretical| >= observed*b/(1+b)
    where b=4e-6*TAU. Bound each decreasing Cauchy basis at that edge.
    """
    w = signed.coefficients(weights)
    if (*range(20), 24, 25) != signed.COLUMNS:
        raise ValueError("changed mass design")
    if len(x.mz) == 0 or len(x.mz) > 65536:
        raise ValueError("invalid observation count")
    polarity = np.sign(params[ptr[:-1], 1])
    centers = x.mz
    basis = np.column_stack(
        (
            np.ones(len(centers)),
            polarity,
            3.0 * (centers - 330) / (centers + 330),
            np.log((x.values[:, 1] + 8.0) / 128.0),
            np.log((x.values[:, 0] + 1.0) / 3.0),
        )
    )
    z = basis @ w[:20].reshape(5, 4)
    coef = np.column_stack((z, np.tile(w[-2:], (len(z), 1))))
    sigma = 0.00008 + centers * 1.05e-6
    minimum = centers * (MARGIN / (1.0 + MARGIN))
    near = np.maximum(0.0, minimum - centers * 1.75e-6)
    maxpair = 1.0 / (1.0 + (near / sigma) ** 2)
    maxima = np.column_stack(
        (
            1.0 / (1.0 + (minimum / 0.000065) ** 4),
            1.0 / (1.0 + (minimum / sigma) ** 2),
            maxpair,
            maxpair,
            np.full(len(z), 1.0 / (1.0 + TAU**2)),
            np.full(len(z), TAU / (1.0 + TAU**2)),
        )
    )
    distant = (np.abs(coef) * maxima).sum() / len(z)
    # FP32 repeated sums followed by binary16 storage. Include a margin for
    # subnormal rounding, and roundoff of the algebraically contracted field.
    sizes = np.r_[np.repeat(np.abs(basis).mean(0), 4), 1.0, 0.5]
    rounding = np.abs(w) @ (sizes * (len(z) * 2**-22 + 2**-10) + 1.0e-7)
    return coef, float(distant + rounding + 1e-6)


@njit(cache=True, nogil=True)
def estimate(vectors, masses, pmz, ptr, params, coef):
    """Shared Student marginal and unrounded contracted calibration."""
    out = np.zeros((len(masses), 2))
    for i, obs in enumerate(pmz):
        sigma = 0.00008 + obs * 1.05e-6
        shift = obs * 1.75e-6 / sigma
        a, b, c, d, e, f = coef[i]
        start, stop = ptr[i], ptr[i + 1]
        for j, mass in enumerate(masses):
            prior = total = moment = 0.0
            for k in range(start, stop):
                if vectors[j, int(params[k, 5])] < params[k, 6]:
                    continue
                z = params[k, 1]
                pred = (params[k, 0] * mass + params[k, 2] - z * lattice.chem.ELECTRON) / abs(z) + params[
                    k, 3
                ] / abs(z)
                den = max(pred, 1.0e-9)
                error = (obs - den) / den * 250000.0
                term = 1.0 + error * error
                prob = params[k, 4] / (term * term * math.sqrt(term))
                prior += params[k, 4]
                total += prob
                if abs(error) > TAU:
                    continue
                r = obs - pred
                u = (r / 0.000065) ** 2
                x = r / sigma
                left = 1.0 / (1.0 + (x - shift) ** 2)
                right = 1.0 / (1.0 + (x + shift) ** 2)
                moment += prob * (
                    a / (1.0 + u * u)
                    + b / (1.0 + x * x)
                    + c * (left + right) * 0.5
                    + d * (left - right)
                    + (e + f * error) / (1.0 + error * error)
                )
            out[j, 0] += math.log((3.0 / 16.0) * total / prior)
            out[j, 1] += moment / total
    return out / len(pmz)


def exact(v, x, vocab, weights):
    grid = SimpleNamespace(formula=v, mass=v @ lattice.MASS)
    values = signed.physical.project(x, vocab, grid, np.array([len(v)]), np.arange(len(v)))
    return signed.transport(values[:, signed.COLUMNS], weights)


def logits(y):
    return np.stack((y[:, 0], y[:, 0] + y[:, 1], y.sum(1)), axis=1)


def survivors(y, bound, k):
    if len(y) <= k:
        return np.arange(len(y))
    keep = np.zeros(len(y), bool)
    for j, r in enumerate(logits(y).T):
        cutoff = np.partition(r, len(r) - k)[len(r) - k]
        keep |= r >= cutoff - (2 * bound if j else 0)
    return np.flatnonzero(keep)


def first(v, y, k):
    if len(v) > 4 * k:
        rows = survivors(y, 0.0, k)
    else:
        rows = np.arange(len(v))
    keys = isomers.formula_keys(v[rows])
    scores = logits(y[rows])
    return np.stack([rows[np.lexsort((keys, -s))[:k]] for s in scores.T])


def rank(x, vocab, weights, offsets=None, *, depth=DEPTH, block=BLOCK, verify=False):
    """Top per-law addresses from one owner's measured pairs, including charge."""
    from time import perf_counter

    if x.counts.shape != (1,) or x.counts[0] != len(x.mz) or depth <= 0:
        raise ValueError("expected one aligned owner")
    bands, ptr, params = lattice.branches(x.adduct, x.mz, vocab)
    coef, bound = envelope(x, ptr, params, weights)
    penalty = parity(x.adduct, vocab)
    shortlisted = checked = 0
    error = mass_s = screen_s = exact_s = 0.0
    final_v = np.empty((0, 16), np.int32)
    final_y = np.empty((0, 3))
    t0 = perf_counter()
    for v in lattice.candidates(bands, block=block, offsets=offsets):
        masses = v @ lattice.MASS
        t1 = perf_counter()
        y = np.column_stack((estimate(v, masses, x.mz, ptr, params, coef), chemical(v, masses, penalty)))
        live = survivors(y, bound, depth)
        t2 = perf_counter()
        if verify:
            ref = lattice.law.evidence(v, masses, x.mz, ptr, params)
            precise = exact(v, x, vocab, weights)
            deviation = np.abs(y[:, 1] - precise).max()
            error = max(error, float(deviation))
            if not np.array_equal(y[:, 0], ref) or deviation > bound:
                raise ValueError(f"uncertified price {(np.abs(ref - y[:, 0]).max(), deviation, bound)}")
            y[:, 1] = precise
            if not np.array_equal(first(v, y, depth), live[first(v[live], y[live], depth)]):
                raise ValueError("bound changed order")
        z = v[live]
        prices = y[live]
        quantized = exact(z, x, vocab, weights)
        if verify and not np.array_equal(quantized, prices[:, 1]):
            raise ValueError("changed rounding from shortlist")
        prices[:, 1] = quantized
        union = np.vstack((final_v, z))
        scores = np.vstack((final_y, prices))
        winners = np.unique(first(union, scores, depth))
        final_v, final_y = union[winners], scores[winners]
        checked += len(v)
        shortlisted += len(z)
        t0, t3 = perf_counter(), t0
        mass_s += t1 - t3
        screen_s += t2 - t1
        exact_s += t0 - t2
    r = first(final_v, final_y, depth)
    if not np.isfinite(final_y).all() or (offsets is not None and checked != offsets[-1]):
        raise ValueError("incomplete scoring")
    return Receipt(final_v[r], final_y[r], shortlisted, checked, error, mass_s, screen_s, exact_s)
