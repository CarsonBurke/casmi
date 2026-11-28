"""Prepare transport hypotheses from cached graph edits and donor fragment projections."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from scripts.diffspec_align.geometry import GEOMETRY, GraphStore


class ShiftHypotheses(NamedTuple):
    edit: np.ndarray
    centres: np.ndarray
    allowed: np.ndarray
    mapped_fraction: np.ndarray


def project_shifts(
    graphs: GraphStore,
    candidate_rows: np.ndarray,
    donor_rows: np.ndarray,
    context: np.ndarray,
    peak_mz: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    whole_delta: np.ndarray,
    charge: np.ndarray,
) -> ShiftHypotheses:
    """Pull atom/bond changes through measured donor fragment masks.

    Each context binds the physical donor's peak axis and the masks in that
    donor's native atom order. The caller verifies this binding before packing.
    Whole shifts are candidate-minus-donor exact neutral formula mass. Peak
    positions and proposed shifts are stored in m/z. The caller supplies
    matching carrier states, so the carrier offset cancels.
    """
    n = len(candidate_rows)
    if (peak_mz.shape != low.shape[:2] or peak_mz.ndim != 2
            or whole_delta.shape != (n,) or charge.shape != (n,)
            or not np.isfinite(whole_delta).all() or not np.isfinite(charge).all()
            or np.any(charge == 0)):
        raise ValueError("expected charged, same-carrier structures and donor-aligned native masks")
    edit, counts = graphs.encode(candidate_rows, donor_rows, low, high, context)
    masses = peak_mz[context]
    measured = np.isfinite(masses) & (masses > 0.)
    local = edit[..., GEOMETRY.index("local_delta_Da")] / np.abs(charge[:, None])
    full = np.broadcast_to(whole_delta[:, None] / np.abs(charge[:, None]), local.shape)
    shifts = np.stack((np.zeros_like(local), full, local), axis=-1)
    centres = (masses[..., None] + shifts).astype(np.float32)
    # Distinct fragment spellings with the same m/z should share one hypothesis.
    # Float32 m/z rounds the same in the sparse matcher.
    full_live = centres[..., 1] != centres[..., 0]
    local_live = ((edit[..., GEOMETRY.index("support")] > 0.)
                  & (centres[..., 2] != centres[..., 0]) & (centres[..., 2] != centres[..., 1]))
    allowed = (np.stack((measured, full_live, local_live), axis=-1)
               & measured[..., None] & (centres > 0.))
    centres[~allowed] = 0.
    ratio = counts[:, 0] / np.maximum(counts[:, 1], 1)
    return ShiftHypotheses(edit, centres, allowed, ratio.astype(np.float32))
