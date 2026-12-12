"""Exact bridge and ring enumeration for one fixed donor projection.

Build a ParentIndex per projected Parts, then consume its spaces in bridge,
ring order for each query. The projection and its contributor arrays must stay
fixed. Only the mass index and frequency terms survive a query.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numba import njit

from scripts.discovery.far_proposer import HYDROGEN, _score
from scripts.discovery.parent_rank import Features, Parts, Space, _valid


@njit(cache=True)
def _sweep(keys, starts, centres):
    """Union inclusive windows in original (left row, precursor, right row) order."""
    count = len(centres)
    if not count:
        return np.empty((0, 3), np.int64), 0
    lower = np.empty(count)
    upper = np.empty(count)
    for c, centre in enumerate(centres):
        tolerance = max(0.005, centre * 15e-6)
        lower[c] = centre - tolerance
        upper[c] = centre + tolerance

    # A left mass above half the last upper endpoint has no right partner.
    stop = np.searchsorted(keys, upper[-1] / 2, side="right")
    rows = np.empty((starts[stop] * count, 3), np.int64)
    lo = np.full(count, len(keys), np.int64)
    hi = np.full(count, len(keys), np.int64)
    used = total = 0
    for run in range(stop):
        # Increasing the left mass can only move a right endpoint down.
        # Subtract in the original order. Comparing sums changes end ties.
        left = keys[run]
        for c in range(count):
            a, b = lower[c] - left, upper[c] - left
            end = hi[c]
            while end and keys[end - 1] > b:
                end -= 1
            start = min(lo[c], end)
            while start and keys[start - 1] >= a:
                start -= 1
            lo[c], hi[c] = start, end

        # The same mass may belong to many drawings. Keep self-pairs and
        # advance the exclusion boundary separately for each drawing.
        for i in range(starts[run], starts[run + 1]):
            last = i
            for c in range(count):
                first = max(last, starts[lo[c]])
                end = starts[hi[c]]
                if end > first:
                    rows[used, 0] = i
                    rows[used, 1] = first
                    rows[used, 2] = end
                    used += 1
                    total += end - first
                    last = end
    return rows[:used], total


class MassIndex:
    """Offsets address projected rows, independently of the observation grid."""

    def __init__(self, mass: np.ndarray):
        if mass.ndim != 1 or not np.isfinite(mass).all() or (mass[1:] < mass[:-1]).any():
            raise ValueError("expected finite sorted mass array")
        self.mass = mass
        self.starts = (
            np.flatnonzero(np.r_[True, mass[1:] != mass[:-1], True]) if len(mass) else np.zeros(1, np.int64)
        )
        self.keys = mass[self.starts[:-1]]

    def ranges(self, centres: np.ndarray) -> tuple[np.ndarray, int]:
        return _sweep(self.keys, self.starts, centres)


class ParentIndex:
    def __init__(self, bank: Parts):
        self.bank = bank
        self.bridge = MassIndex(bank.mass)
        self.ring = MassIndex(bank.mass - HYDROGEN)
        self.frequency = 0.35 * np.minimum(5.0, bank.logcount)

    def spaces(self, evidence) -> Iterator[Space]:
        """Yield bridge then ring, sharing the donor and ion reduction only within this query."""
        bank = self.bank
        centres, peaks, cosine = evidence
        if not np.isfinite(centres).all() or (centres[1:] < centres[:-1]).any():
            raise ValueError("expected finite sorted precursor centres")
        analog = np.maximum.reduceat(cosine[bank.owner], bank.off)
        side = self.frequency + (3 * peaks[0] + 2 * peaks[1])[bank.rep]
        for ring, index in ((False, self.bridge), (True, self.ring)):
            features = Features(
                index.mass,
                centres,
                bank.atom,
                bank.allowed,
                bank.logcount,
                bank.rep,
                peaks,
                bank.flags,
                analog,
                ring,
            )
            ranges, size = index.ranges(centres)
            scores, pairs = _score(ranges, size, index.mass, centres, bank.atom, bank.allowed, side, analog)
            del ranges
            if ring:
                k = _valid(scores, pairs, bank.flags)
                scores, pairs = scores[:k], pairs[:k]
            yield Space(scores, pairs, features)
