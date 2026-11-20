"""Relative intensity marks from held-out, chance-adjusted peak recurrence.

The mark ratio conditions on an already recorded peak. The observable bin
likelihood below is a separate normalized reference for channels that also
claim to explain which events were recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


MARK_EDGES = np.array([-16, -12, -10, -8, -6, -5, -4, -3, -2, -1, -.5, -.2, -.05])
MASS_EDGES = np.array([.25, .5, .75])
MARK_SHAPE = (len(MASS_EDGES) + 1, len(MARK_EDGES) + 2)
MASS_SHIFTS = (-.45, -.25, .25, .45)
FORMAT = "c2-recurrence-marks-v1"


@dataclass(frozen=True)
class MarkContext:
    library: str
    instrument: str
    adduct: str
    energies: tuple[float, ...]
    energy_units: str

    def groups(self) -> tuple[tuple[str, ...], ...]:
        """Within instrument and energy or progressively pooled acquisition groups."""
        full = (self.library, self.instrument, self.adduct, self.energy_units,
                *(str(float(ce)) for ce in self.energies))
        return full, full[:2], full[:1]


def mark_coordinates(mz, intensity, pmz):
    """Return log relative height and categorical mass/height indices.

    Zero is an atom for base-peak ties. All other positive intensities occupy
    contiguous log-height intervals, including an open lower tail.
    """
    if len(mz) == 0:
        return np.empty(0, np.float32), np.empty(0, np.int64), np.empty(0, np.int64)
    base = np.max(intensity)
    log_relative = np.log(intensity, dtype=np.float64) - np.log(float(base))
    mass = np.searchsorted(MASS_EDGES, mz / pmz)
    mark = np.searchsorted(MARK_EDGES, log_relative)
    mark[intensity == base] = MARK_SHAPE[1] - 1
    return log_relative.astype(np.float32), mass, mark


class PeakMarkModel:
    """Small immutable lookup table across exact and pooled measured contexts."""

    def __init__(self, tables):
        self.tables = tables

    @classmethod
    def load(cls, path: Path | str) -> PeakMarkModel:
        data = json.loads(Path(path).read_text())
        if data["format"] != FORMAT:
            raise ValueError("Unsupported peak mark model format")
        tables = {}
        for entry in data["tables"]:
            key = tuple(entry["context"])
            ratio = np.asarray(entry["log_ratio"], dtype=np.float32)
            if key in tables or ratio.shape != MARK_SHAPE or not np.isfinite(ratio).all():
                raise ValueError("Invalid peak mark table")
            tables[key] = ratio
        return cls(tables)

    def score(self, mz, intensity, *, pmz, group: MarkContext | None):
        """One log height and log recurrence/background mark ratio per peak."""
        z, mass, mark = mark_coordinates(mz, intensity, pmz)
        if group is not None:
            for key in group.groups():
                table = self.tables.get(key)
                if table is not None:
                    return z, table[mass, mark]
        return z, np.zeros(z.shape, np.float32)


def match_masses(query, ordered_target):
    """Whether the closest target centroid lies within 10 ppm plus 2 mDa."""
    if len(ordered_target) == 0:
        return np.zeros(len(query), dtype=bool)
    at = np.searchsorted(ordered_target, query)
    low = ordered_target[np.maximum(at - 1, 0)]
    high = ordered_target[np.minimum(at, len(ordered_target) - 1)]
    return np.minimum(np.abs(query - low), np.abs(query - high)) <= .002 + 1e-5 * query


def recurrence_counts(mz, intensity, pmz, ordered_target):
    """Per-mark tested, recurring, shifted-tested and chance-match counts."""
    _, mass, mark = mark_coordinates(mz, intensity, pmz)
    cells = mass * MARK_SHAPE[1] + mark
    total = np.bincount(cells, minlength=np.prod(MARK_SHAPE))
    matched = np.bincount(cells[match_masses(mz, ordered_target)], minlength=len(total))
    shifted_total = np.zeros_like(total)
    shifted_match = np.zeros_like(total)
    for delta in MASS_SHIFTS:
        shifted = mz + delta
        supported = (shifted > 0) & (shifted <= pmz + 2)
        shifted_total += np.bincount(cells[supported], minlength=len(total))
        shifted_match += np.bincount(
            cells[supported & match_masses(shifted, ordered_target)], minlength=len(total)
        )
    return np.stack([total, matched, shifted_total, shifted_match]).reshape(4, *MARK_SHAPE)


def fit_mark_table(counts, prior=32.0):
    """Fit normalized mark masses and recurrence probability for each mass bin.

    If c is the shifted chance rate, an observed match has probability
    t + (1-t)c, where t is recurrence. A common empirical mark prior
    regularizes both components. This shrinks sparse mass/height cells
    toward a neutral ratio rather than applying a height cutoff.
    """
    total, matched, shifted_total, shifted_match = counts
    marginal = (total + 1) / (total.sum(axis=-1, keepdims=True) + total.shape[-1])
    chance = (shifted_match + .5) / (shifted_total + 1)
    recurring = np.clip((matched - total * chance) / (1 - chance), 0, total)
    background = total - recurring
    signal_marks = (recurring + prior * marginal) / (recurring.sum(axis=-1, keepdims=True) + prior)
    background_marks = (background + prior * marginal) / (background.sum(axis=-1, keepdims=True) + prior)
    # Posterior predictions for held-out recurrence calibration.
    p = (recurring + .5) / (total + 1)
    p_match = p + (1 - p) * chance
    # Predicted match chance with the mark marginalized in each mass band.
    p_unmarked = (total * p_match).sum(axis=-1, keepdims=True) / np.maximum(
        total.sum(axis=-1, keepdims=True), 1
    )
    p_unmarked = np.where(total.sum(axis=-1, keepdims=True) > 0, p_unmarked, .5)
    return signal_marks, background_marks, p_match, p_unmarked


def observable_log_likelihood(detection, mark_probability, observed_mark, observable, *, export_complete):
    """Reference log likelihood over a declared region of disjoint event bins.

    A mark index of -1 denotes an empty bin. Conditional mark probabilities
    normalize across marks. Unresolved export censoring yields no score.
    Bins outside the observable region do not enter the law.
    """
    if not export_complete:
        return None
    detection = np.asarray(detection, dtype=np.float64)
    mark_probability = np.asarray(mark_probability, dtype=np.float64)
    observed_mark = np.asarray(observed_mark)
    observable = np.asarray(observable)
    if (detection.ndim != 1 or observable.dtype != np.bool_ or observable.shape != detection.shape
            or observed_mark.shape != detection.shape or mark_probability.ndim != 2
            or mark_probability.shape[0] != len(detection)):
        raise ValueError("Observable bin dimensions do not match")
    d = detection[observable]
    marks = mark_probability[observable]
    observed = observed_mark[observable]
    if (not np.isfinite(d).all() or np.any((d < 0) | (d > 1))
            or not np.isfinite(marks).all() or np.any(marks < 0)
            or not np.allclose(marks.sum(axis=-1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid detection or mark law")
    if not np.issubdtype(observed.dtype, np.integer) or np.any((observed < -1) | (observed >= marks.shape[1])):
        raise ValueError("Invalid observed mark")
    present = observed >= 0
    with np.errstate(divide="ignore"):
        return float(np.log(d[present]).sum() + np.log(marks[present, observed[present]]).sum()
                     + np.log1p(-d[~present]).sum())
