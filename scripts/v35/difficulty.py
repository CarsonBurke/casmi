"""Anonymous raw FoldA competition summaries and a fit-only scan support check.

The support check can flag distribution shift. It does not estimate correctness.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.spatial import cKDTree

from casmi.eval.replay import require

SCALES = np.array([np.log(1.10), 5.0, 8.0, 0.10, 1.0])
FEATURES = ("charge", "domain", "log_mz", "energy", "peaks", "overlap", "gap")


def _choose3(n):
    return n * (n - 1) * (n - 2) / 6


def ambiguity_at_four(start, ordered):
    """Exact probability of a top tie or gap ≤1 nat. Input is descending millinats per scan."""
    size = np.diff(start)
    scan = np.repeat(np.arange(len(size)), size)
    require(
        start[0] == 0
        and size.min() >= 2
        and ordered.shape == scan.shape
        and ((np.diff(scan) != 0) | (np.diff(ordered) <= 0)).all(),
        "unordered competition",
    )
    # A candidate wins clearly iff all three other draws fall more than a nat below it.
    # For each candidate count strictly weaker rivals with a single segmented search.
    stride = int(np.ptp(ordered)) + 1002
    values = scan * stride - ordered
    weak = start[scan + 1] - np.searchsorted(values, values + 1000, side="right")
    clear = _choose3(weak)
    k = size >= 4
    result = np.full((2, len(size)), np.nan)
    result[0, k] = 1 - clear[start[:-1][k]] / _choose3(size[k] - 1)
    result[1, k] = 1 - np.add.reduceat(clear, start[:-1])[k] / (size[k] * _choose3(size[k] - 1) / 4)
    return result


def support_overlap(off, obs, pair, count):
    """Jaccard similarity of the two graphs' measured ion supports."""
    row = np.repeat(np.arange(len(count)), count)
    ion = np.arange(len(row)) - np.repeat(count.cumsum() - count, count)

    def matched(slot):
        pos = off[slot[row]] + ion
        return (obs[pos, 0] > 0) & (obs[pos, 4] > 0) & (obs[pos, 6] == 0) & (obs[pos, 7] > 0)

    x, y = map(matched, pair.T)
    shared = np.bincount(row[x & y], minlength=len(count))
    union = np.bincount(row[x | y], minlength=len(count))
    return np.divide(shared, union, out=np.full(len(count), np.nan), where=union > 0)


@dataclass(frozen=True)
class Scans:
    width: np.ndarray
    gap: np.ndarray
    concentration: np.ndarray
    keep_four: np.ndarray
    any_four: np.ndarray
    overlap: np.ndarray
    peaks: np.ndarray
    top_pair_tie: np.ndarray
    mz: np.ndarray
    charge: np.ndarray
    energy: np.ndarray
    domain: np.ndarray

    def take(self, mask):
        return Scans(*(getattr(self, f.name)[mask] for f in fields(self)))

    def coordinates(self):
        return np.column_stack(
            (self.charge, self.domain, np.log(self.mz), self.energy, self.peaks, self.overlap, self.gap)
        )


def summarize(start, off, obs, raw, *, charge, domain, mz, ce):
    """The only physical inputs are the ragged matching tape and raw likelihood."""
    width = np.diff(start)
    require(
        width.size > 0
        and width.min() >= 2
        and start[0] == off[0] == 0
        and start[-1] == len(raw) == len(off) - 1
        and raw.ndim == 1
        and obs.shape == (off[-1], 16)
        and np.isfinite(raw).all()
        and np.isfinite(mz).all()
        and (mz > 0).all()
        and charge.shape == domain.shape == mz.shape == width.shape
        and ce.ndim == 2
        and len(ce) == len(width),
        "invalid acquisition or score axes",
    )
    scan = np.repeat(np.arange(len(width)), width)
    count = np.diff(off)[start[:-1]]
    require(
        ((count >= 0) & (count <= 48)).all() and np.array_equal(count[scan], np.diff(off)),
        "different ion grids within acquisition",
    )
    pos = start[:-1]
    milli = np.rint(raw.astype(float) * 1000).astype(np.int64)
    order = np.lexsort((-milli, scan))
    ordered = milli[order]
    gap = (ordered[pos] - ordered[pos + 1]) / 1000
    concentration = 1 / np.add.reduceat(np.exp((ordered - ordered[pos][scan]) / 1000), pos)
    keep_four, any_four = ambiguity_at_four(start, ordered)
    overlap = support_overlap(off, obs, order[pos[:, None] + np.arange(2)], count)
    tie = (width > 2) & (ordered[pos + 1] == ordered[pos + np.minimum(width - 1, 2)])
    overlap[tie] = np.nan
    recorded = np.isfinite(ce) & (ce > 0)
    energy = np.divide(
        np.where(recorded, ce.astype(float), 0).sum(1),
        recorded.sum(1),
        out=np.full(len(width), np.nan),
        where=recorded.any(1),
    )
    return Scans(
        width, gap, concentration, keep_four, any_four, overlap, count, tie, mz, charge, energy, domain
    )


def nearest(reference, point, dims=5):
    """Exact charge and instrument, scaled Chebyshev distance in remaining coordinates."""
    require(
        reference.ndim == point.ndim == 2
        and 1 <= dims <= len(SCALES)
        and reference.shape[1] == point.shape[1] == len(FEATURES),
        "wrong support dimensions",
    )
    dist, index = np.full(len(point), np.inf), np.full(len(point), -1, dtype=np.int64)
    good = np.isfinite(point[:, : 2 + dims]).all(1)
    selected = slice(2, 2 + dims)
    for key in np.unique(point[good, :2], axis=0):
        fit = np.flatnonzero((reference[:, :2] == key).all(1) & np.isfinite(reference[:, selected]).all(1))
        if not len(fit):
            continue
        rows = np.flatnonzero(good & (point[:, :2] == key).all(1))
        tree = cKDTree(reference[fit, selected] / SCALES[:dims])
        distance, where = tree.query(point[rows, selected] / SCALES[:dims], p=np.inf, workers=1)
        dist[rows] = distance
        index[rows] = fit[where]
    return dist, index


@dataclass(frozen=True)
class Detector:
    reference: np.ndarray
    radius: float
    minimum_gap: float

    @classmethod
    def calibrate(cls, reference, validation):
        require((reference.width >= 4).all() and (validation.width >= 4).all(), "need multiway scans")
        coordinates = reference.coordinates()
        complete = coordinates[np.isfinite(coordinates).all(1)]
        distance, _ = nearest(complete, validation.coordinates())
        finite = distance[np.isfinite(distance)]
        require(len(finite) > 0 and len(complete) > 0, "no supported calibration scans")
        return cls(complete, float(np.quantile(finite, 0.95)), float(np.quantile(reference.gap, 0.10)))

    def inspect(self, scans):
        """Return flags per scan, without altering its candidate scores."""
        distance, _ = nearest(self.reference, scans.coordinates())
        supported = (distance <= self.radius) & (scans.width >= 4)
        confident = (scans.gap >= self.minimum_gap) & (scans.gap > 0)
        return dict(supported=supported, clear=confident, accepted=supported & confident)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            reference = archive["reference"]
            radius, gap = archive["radius"].item(), archive["minimum_gap"].item()
            require(
                tuple(archive["features"]) == FEATURES
                and np.array_equal(archive["scales"], SCALES)
                and reference.ndim == 2
                and reference.shape[1] == len(FEATURES)
                and len(reference)
                and np.isfinite(reference).all()
                and np.isfinite([radius, gap]).all()
                and radius >= 0
                and gap >= 0,
                "invalid difficulty reference",
            )
        return cls(reference, radius, gap)

    def save(self, path):
        with path.open("xb") as f:
            np.savez(
                f,
                reference=self.reference,
                features=FEATURES,
                scales=SCALES,
                radius=self.radius,
                minimum_gap=self.minimum_gap,
            )
