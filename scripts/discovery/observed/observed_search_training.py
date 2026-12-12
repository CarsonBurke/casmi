"""Authenticated FIT projection for a raw composition likelihood.

Only the issuer sees the broader approved training blocks. Yield physically
detached FIT rows and no development or reserve acquisitions.
"""

from __future__ import annotations

import numpy as np

from casmi import chem
from casmi.inverse import observed_search as search
from scripts.discovery import fit_projection, panel_spectra, rel_bank_issue, scan_rows
from scripts.discovery.refit_model_data import require


def take(batch, indices):
    """Extract full, contiguous acquisitions by complete owner; do not cap peaks."""
    lengths = np.diff(batch.owner_offsets)[indices]
    owner_offsets = np.r_[np.int64(0), lengths.cumsum()]
    scan = np.arange(owner_offsets[-1]) + np.repeat(
        batch.owner_offsets[indices] - owner_offsets[:-1], lengths
    )
    n = np.diff(batch.peak_off)[scan]
    peak_off = np.r_[np.int64(0), n.cumsum()]
    peak = np.arange(peak_off[-1]) + np.repeat(batch.peak_off[scan] - peak_off[:-1], n)
    return panel_spectra.TrainingBatch(
        **{name: getattr(batch, name)[scan] for name in (*panel_spectra.COLUMNS, "ce")},
        owner_offsets=owner_offsets,
        peak_off=peak_off,
        mz=batch.mz[peak],
        intensity=batch.intensity[peak],
        _vocab=batch._vocab,
    )


def blocks():
    ordered = scan_rows.physical(fit_projection.fit_rows())
    owners, vectors = rel_bank_issue._fit_formula()
    q = scan = 0
    for source in panel_spectra.TrainingSpectra():
        keep = np.flatnonzero(np.isin(source.owners, owners, assume_unique=True))
        if not len(keep):
            continue
        batch = take(source, keep)
        witness = ordered[scan : scan + len(batch)]
        end = q + len(keep)
        require(
            np.array_equal(batch.owners, owners[q:end])
            and np.array_equal(batch.scan, witness[:, 0])
            and np.array_equal(batch.mol_id, witness[:, 1]),
            "changed FIT axes",
        )
        yield batch, vectors[q:end]
        q = end
        scan += len(batch)
    require(q == len(owners) and scan == len(ordered), "incomplete FIT projection")


def declared(batch, grid):
    q, ad, pmz = search.measurements(batch)
    center = np.empty_like(pmz, np.float64)
    for j in np.unique(ad):
        mask = ad == j
        center[mask] = chem.parse_adduct(batch._vocab[j]).neutral_mass(pmz[mask])
    row, group = search.intervals(grid.mass, center)
    code = np.unique(q[row] * len(grid.mass) + group)
    return np.divmod(code, len(grid.mass))
