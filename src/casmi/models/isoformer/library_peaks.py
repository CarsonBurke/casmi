from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi.models.analog_ctx.alignment import align_peaks
from casmi.pipeline.analogs import TOL_DA
from casmi.models.isoformer.library import N_ALIGNMENTS, PEAK_FEATURES


@njit(cache=True, nogil=True)
def _matches(mz_a, mz_b, shift, tol, out_a, out_b, n):
    lo = 0
    for i in range(len(mz_a)):
        t = np.float64(mz_a[i]) - shift
        while lo < len(mz_b) and mz_b[lo] < t - tol:
            lo += 1
        j = lo
        while j < len(mz_b) and mz_b[j] <= t + tol:
            if n < len(out_a):
                out_a[n] = i
                out_b[n] = j
            n += 1
            j += 1
    return n


@njit(cache=True, nogil=True)
def modified_cosine(mz_a, w_a, mz_b, w_b, shift, tol):
    size = 2 * (len(mz_a) + len(mz_b)) + 1
    while True:
        ia = np.empty(size, np.int64)
        ib = np.empty(size, np.int64)
        n = _matches(mz_a, mz_b, 0.0, tol, ia, ib, 0)
        if abs(shift) > tol:
            n = _matches(mz_a, mz_b, shift, tol, ia, ib, n)
        if n <= size:
            break
        size = n
    prod = np.empty(n, np.float64)
    for k in range(n):
        prod[k] = np.float64(w_a[ia[k]]) * np.float64(w_b[ib[k]])
    used_a = np.zeros(len(mz_a), np.bool_)
    used_b = np.zeros(len(mz_b), np.bool_)
    score, matched = 0.0, 0
    for k in np.argsort(-prod, kind="mergesort"):
        if not used_a[ia[k]] and not used_b[ib[k]]:
            used_a[ia[k]] = True
            used_b[ib[k]] = True
            score += prod[k]
            matched += 1
    return score, matched


@dataclass(frozen=True)
class Ion:
    mz: float
    charge: int
    carrier_mass: float
    monomer: bool


@dataclass(frozen=True)
class AlignedReference:
    peak: np.ndarray
    valid: np.ndarray
    direct: np.ndarray
    cosine: float
    modified_cosine: float
    matched_ions: int


@dataclass(frozen=True)
class PreparedReference:
    ion: Ion
    size: int
    indices: np.ndarray
    mz: np.ndarray
    weight: np.ndarray


def prepare_reference(mz: np.ndarray, sqrt_weight: np.ndarray, ion: Ion) -> PreparedReference:
    idx = np.flatnonzero((mz < ion.mz - 1.6) & (sqrt_weight > 0))
    weight = sqrt_weight[idx].astype(np.float64)
    if len(weight):
        weight /= np.linalg.norm(weight)
    return PreparedReference(ion, len(mz), idx, mz[idx], weight)


def _loss_shift(query: Ion, donor: Ion) -> float | None:
    shift = query.mz - donor.mz
    if (query.charge == donor.charge and abs(query.charge) == 1 and query.monomer and donor.monomer
            and abs(shift) > 2 * TOL_DA):
        return shift
    return None


def _cosines(query: PreparedReference, donor: PreparedReference, loss: float | None) -> tuple[float, float, int]:
    qm, qw, dm, dw = query.mz, query.weight, donor.mz, donor.weight
    cosine, n_direct = modified_cosine(qm, qw, dm, dw, 0.0, TOL_DA)
    modified, matching = (cosine, n_direct) if loss is None else modified_cosine(qm, qw, dm, dw, loss, TOL_DA)
    return float(cosine), float(modified), int(matching)


def reference_cosines(query: PreparedReference, donor: PreparedReference) -> tuple[float, float, int]:
    if query.ion.charge * donor.ion.charge <= 0 or not len(query.mz) or not len(donor.mz):
        return 0.0, 0.0, 0
    return _cosines(query, donor, _loss_shift(query.ion, donor.ion))


def align_reference(
    query_mz: np.ndarray,
    query_sqrt_weight: np.ndarray,
    query_ion: Ion,
    donor_mz: np.ndarray,
    donor_sqrt_weight: np.ndarray,
    donor_ion: Ion,
) -> AlignedReference:
    return align_prepared_reference(prepare_reference(query_mz, query_sqrt_weight, query_ion),
                                    prepare_reference(donor_mz, donor_sqrt_weight, donor_ion))


def align_prepared_reference(query: PreparedReference, donor: PreparedReference) -> AlignedReference:
    peak = np.zeros((query.size, PEAK_FEATURES), dtype=np.float32)
    no_match = np.zeros(query.size, dtype=bool)
    query_ion, donor_ion = query.ion, donor.ion
    if query_ion.charge * donor_ion.charge <= 0 or not len(query.mz) or not len(donor.mz):
        return AlignedReference(peak, no_match, no_match.copy(), 0.0, 0.0, 0)

    q_idx, qw, dw = query.indices, query.weight, donor.weight
    comparable_losses = (query_ion.charge == donor_ion.charge and abs(query_ion.charge) == 1
                         and query_ion.monomer and donor_ion.monomer)
    precursor_shift = query_ion.mz - donor_ion.mz
    carrier_shift = query_ion.carrier_mass - donor_ion.carrier_mass
    neutral_shift = precursor_shift - carrier_shift
    separation = 2 * TOL_DA
    loss = _loss_shift(query_ion, donor_ion)
    neutral = (neutral_shift if comparable_losses and abs(carrier_shift) > separation
               and abs(neutral_shift) > separation else None)
    aligned = align_peaks(query.mz, donor.mz, neutral, loss)
    matches = aligned.donor >= 0
    peak[q_idx, 0] = qw
    for channel in range(N_ALIGNMENTS):
        present = matches[:, channel]
        peak[q_idx[present], 1 + 2 * channel] = dw[aligned.donor[present, channel]]
        peak[q_idx[present], 2 + 2 * channel] = aligned.residual[present, channel] / TOL_DA

    direct = no_match.copy()
    direct[q_idx] = matches[:, 0]
    valid = no_match
    valid[q_idx] = matches.any(axis=1)
    peak[~valid] = 0
    return AlignedReference(peak, valid, direct, *_cosines(query, donor, loss))
