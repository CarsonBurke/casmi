"""Physical peak and fragment correspondence for spectrum analogs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi.analogs import TOL_DA
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES

FRAGMENT_TOL_DA = 0.01
H_MASS = ELEMENT_MASSES[ELEMENT_INDEX["H"]]
H_SHIFTS = np.arange(-2, 3) * H_MASS


@dataclass(frozen=True, slots=True)
class PeakAlignment:
    """One donor peak index and signed residual per query peak and alignment channel.

    Channels are direct, exact formula shift, and measured neutral loss. Missing
    donor indices are -1. The latter two channels share the same mass relation
    when theoretical and observed precursor differences coincide.
    """

    donor: np.ndarray
    residual: np.ndarray


def align_peaks(query: np.ndarray, donor: np.ndarray, formula_delta: float | None,
                precursor_delta: float | None, tol: float = TOL_DA) -> PeakAlignment:
    indices = np.full((len(query), 3), -1, dtype=np.int32)
    residuals = np.zeros(indices.shape, dtype=np.float32)
    if not len(donor):
        return PeakAlignment(indices, residuals)
    for channel, delta in enumerate((0.0, formula_delta, precursor_delta)):
        if delta is None:
            continue
        target = query.astype(np.float64) - delta
        right = np.searchsorted(donor, target).clip(max=len(donor) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(np.abs(donor[left] - target) <= np.abs(donor[right] - target), left, right)
        error = donor[nearest] - target
        good = np.abs(error) <= tol
        indices[good, channel] = nearest[good]
        residuals[good, channel] = error[good]
    return PeakAlignment(indices, residuals)


def exclusive_pairs(query: np.ndarray, donor: np.ndarray, delta: float,
                    tol: float = TOL_DA) -> tuple[np.ndarray, ...]:
    """Keep mutually unique direct or exact-shift matches, independent of feature weights."""
    q = align_peaks(query, donor, delta, None, tol).donor[:, :2]
    r = align_peaks(donor, query, -delta, None, tol).donor[:, :2]
    qi = np.flatnonzero((q >= 0).sum(axis=1) == 1)
    shifted = q[qi, 1] >= 0
    ri = q[qi, shifted.astype(np.int64)]
    keep = ((r[ri] >= 0).sum(axis=1) == 1) & (r[ri, shifted.astype(np.int64)] == qi)
    return qi[keep], ri[keep], shifted[keep]


@dataclass(frozen=True, slots=True)
class FragmentIndex:
    """View of a cached drawn-graph cleavage record indexed by exact fragment mass."""

    vectors: np.ndarray
    masses: np.ndarray
    order: np.ndarray
    by_mass: np.ndarray
    offsets: np.ndarray
    frag_order: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def from_store(cls, store, row: int) -> FragmentIndex:
        vectors, masses = store.formula_table(row)
        order = np.argsort(masses)
        low, high, _, _, formula_rows = store.fragments(row)
        offsets = np.r_[0, np.cumsum(np.bincount(formula_rows, minlength=len(masses)))]
        return cls(vectors, masses, order, masses[order], offsets, np.argsort(formula_rows, kind="stable"),
                   low, high)

    def formulas_near(self, mass: float) -> np.ndarray:
        center = mass + H_SHIFTS
        start = np.searchsorted(self.by_mass, center - FRAGMENT_TOL_DA)
        stop = np.searchsorted(self.by_mass, center + FRAGMENT_TOL_DA)
        return self.order[np.concatenate([np.arange(a, b) for a, b in zip(start, stop, strict=True)])]

    def fragments(self, formula: int) -> np.ndarray:
        return self.frag_order[self.offsets[formula]:self.offsets[formula + 1]]


@njit(cache=True, nogil=True)
def project(low, high, original, mapped):
    """Translate subset masks into common candidate atom coordinates."""
    output = np.zeros((len(low), 2), np.uint64)
    for f in range(len(low)):
        for a, b in zip(original, mapped):
            source = low[f] if a < 64 else high[f]
            if (source >> np.uint64(a % 64)) & np.uint64(1):
                output[f, b // 64] |= np.uint64(1) << np.uint64(b % 64)
    return output


def fragment_support(
    query: FragmentIndex, donor: FragmentIndex, query_mass: float, donor_mass: float,
    delta: np.ndarray, mapping: np.ndarray,
) -> tuple[bool, bool]:
    """Support by elemental difference alone and with shared fragment atoms.

    Both fragments permit the same ±2 H offset to their measured ion masses.
    The graph check requires a nonempty shared fragment and equality on every
    mapped atom. Atoms outside the correspondence may differ.
    """
    q_form = query.formulas_near(query_mass)
    r_form = donor.formulas_near(donor_mass)
    if not len(q_form) or not len(r_form):
        return False, False
    qi, ri = np.nonzero(np.all(query.vectors[q_form, None, :] - donor.vectors[r_form] == delta, axis=-1))
    if not len(qi):
        return False, False
    qa = np.flatnonzero(mapping >= 0)
    ra = mapping[qa]
    for q, r in zip(q_form[qi], r_form[ri], strict=True):
        qf, rf = query.fragments(q), donor.fragments(r)
        qp = project(query.low[qf], query.high[qf], qa, qa)
        rp = project(donor.low[rf], donor.high[rf], ra, qa)
        if not np.any(qp) or not np.any(rp):
            continue
        ref = {(int(a), int(b)) for a, b in rp if a or b}
        if any((int(a), int(b)) in ref for a, b in qp if a or b):
            return True, True
    return True, False
