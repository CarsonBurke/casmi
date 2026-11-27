"""Acquisition and slate pooling for fixed Forward-v3 distribution readouts."""

from __future__ import annotations

import numpy as np


def mean_by(index, values, counts):
    return np.bincount(index, weights=values, minlength=len(counts)) / np.maximum(counts, 1)


def slate_mass(bags, scans, mass, cells, counts, n_scans):
    """Standardize observed-support log mass against the frozen acquisition slate."""
    _, group, size = np.unique(bags.astype(np.int64) * n_scans + scans,
                               return_inverse=True, return_counts=True)
    log_mass = np.log(np.maximum(mass, 1e-8))
    centered = log_mass - mean_by(group, log_mass, size)[group]
    scale = np.sqrt(mean_by(group, centered ** 2, size)[group])
    relative = centered / np.maximum(scale, .25)
    return mean_by(cells, relative, counts)


def curve_agreement(spectra, scans, cells, counts, observed, predicted):
    """Compare within-acquisition-family known single-energy fragmentation slopes.

    The projected slope is the mean centered mass ratio times standardized energy.
    Scaling within each group makes the error independent of its energy units.
    Constant or missing energy contributes zero information.
    """
    unique, inverse = np.unique(scans, return_inverse=True)
    ce = spectra.ce[unique]
    finite = np.isfinite(ce)
    energy = np.where(finite, ce, 0).sum(axis=1)
    keep = (finite.sum(axis=1) == 1) & (energy > 0)
    valid = keep[inverse]
    coverage = {"single_positive_scans": int(keep.sum()), "eligible_groups": 0, "eligible_rows": 0}
    if not valid.any():
        return np.zeros(len(counts)), coverage

    properties = np.column_stack((spectra.adduct_id[unique], spectra.domain_id[unique], spectra.lib_id[unique]))
    categories, family = np.unique(properties, axis=0, return_inverse=True)
    selected = cells[valid]
    _, first, group, size = np.unique(selected.astype(np.int64) * len(categories) + family[inverse[valid]],
                                      return_index=True, return_inverse=True, return_counts=True)
    energy = energy[inverse[valid]].astype(np.float64)
    centered = energy - mean_by(group, energy, size)[group]
    scale = np.sqrt(mean_by(group, centered ** 2, size))
    eligible = (size >= 2) & (scale > 0)
    slope_error = mean_by(group, (predicted[valid] - observed[valid]) * centered, size)
    score = -np.divide(np.abs(slope_error), scale, out=np.zeros_like(scale), where=eligible)
    votes = selected[first[eligible]]
    vote_count = np.bincount(votes, minlength=len(counts))
    coverage.update(eligible_groups=len(votes), eligible_rows=int(np.count_nonzero(vote_count)))
    return mean_by(votes, score[eligible], vote_count), coverage
