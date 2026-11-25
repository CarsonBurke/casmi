"""Translate measured reference peaks without using a query structure or formula."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.analog_ctx.alignment import align_peaks
from casmi.analogs import TOL_DA
from casmi.isoformer.library import N_ALIGNMENTS, PEAK_FEATURES
from casmi.studies.netseed import modified_cosine


@dataclass(frozen=True)
class Ion:
    """Measured precursor and the carrier of its recorded adduct."""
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


def align_reference(
    query_mz: np.ndarray,
    query_sqrt_weight: np.ndarray,
    query_ion: Ion,
    donor_mz: np.ndarray,
    donor_sqrt_weight: np.ndarray,
    donor_ion: Ion,
) -> AlignedReference:
    """Aligned rows in native query peak order, including zeros at unmatched local positions.

    The query weights are square-root intensities as stored by the native
    PackedSpectra builder. The donor uses the same power after cleaning away
    its precursor region. In addition to invariant m/z, equal neutral losses
    match donor peaks at query m/z minus the measured precursor difference.
    Across different carriers, also test the carrier-adjusted neutral mass
    shift. Candidate elemental deltas travel separately in pair features.
    """
    peak = np.zeros((len(query_mz), PEAK_FEATURES), dtype=np.float32)
    no_match = np.zeros(len(query_mz), dtype=bool)
    if query_ion.charge * donor_ion.charge <= 0:
        return AlignedReference(peak, no_match, no_match.copy(), 0.0, 0.0, 0)

    # Preserve original local indices. Removing the precursor here never
    # reindexes the sidecar relative to the model's selected peak positions.
    q_idx = np.flatnonzero((query_mz < query_ion.mz - 1.6) & (query_sqrt_weight > 0))
    d_idx = np.flatnonzero((donor_mz < donor_ion.mz - 1.6) & (donor_sqrt_weight > 0))
    if len(q_idx) == 0 or len(d_idx) == 0:
        return AlignedReference(peak, no_match, no_match.copy(), 0.0, 0.0, 0)
    qm, dm = query_mz[q_idx], donor_mz[d_idx]
    qw, dw = query_sqrt_weight[q_idx].astype(np.float64), donor_sqrt_weight[d_idx].astype(np.float64)
    qw /= np.linalg.norm(qw)
    dw /= np.linalg.norm(dw)

    same_charge = query_ion.charge == donor_ion.charge
    comparable_losses = same_charge and abs(query_ion.charge) == 1 and query_ion.monomer and donor_ion.monomer
    precursor_shift = query_ion.mz - donor_ion.mz
    carrier_shift = query_ion.carrier_mass - donor_ion.carrier_mass
    neutral_shift = precursor_shift - carrier_shift
    # Disjoint windows give each hypothesis separate evidence. Prefer the
    # measured loss window if the neutral hypothesis would duplicate it.
    separation = 2 * TOL_DA
    loss = precursor_shift if comparable_losses and abs(precursor_shift) > separation else None
    neutral = (neutral_shift if comparable_losses and abs(carrier_shift) > separation
               and abs(neutral_shift) > separation else None)
    aligned = align_peaks(qm, dm, neutral, loss)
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
    cosine, n_direct = modified_cosine(qm, qw, dm, dw, 0.0, TOL_DA)
    modified, matching = (cosine, n_direct) if loss is None else modified_cosine(qm, qw, dm, dw, loss, TOL_DA)
    return AlignedReference(peak, valid, direct, float(cosine), float(modified), int(matching))
