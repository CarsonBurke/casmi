"""Candidate-side search on packed V4 owner fingerprints and measured acquisition ranks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from casmi.fingerprint_bits import _bits, _popcount


@njit(cache=True, nogil=True, parallel=True)
def _nearest(candidates, bank, bank_bits, order, sorted_bits, donor_scan, component, fold, blocked, held_fold,
             exact_owner, k, minimum):
    owners = np.full((len(candidates), k), -1, np.int32)
    scans = np.full_like(owners, -1)
    scores = np.zeros(owners.shape, np.float64)
    for row in prange(len(candidates)):
        query_bits = _bits(candidates[row])
        if query_bits == 0:
            continue
        cutoff = minimum
        prune = np.nextafter(cutoff, -np.inf)
        # The popcount ratio is an upper bound on the Jaccard intersection.
        # Round outwards before exact checking to retain threshold ties.
        left = np.searchsorted(sorted_bits, int(np.floor(minimum * query_bits)))
        right = np.searchsorted(sorted_bits, int(np.ceil(query_bits / minimum)), side="right")
        for pos in range(left, right):
            donor = order[pos]
            if (donor == exact_owner[row] or component[donor] == blocked[row] or fold[donor] == held_fold[row]):
                continue
            n = bank_bits[donor]
            if min(query_bits, n) < prune * max(query_bits, n):
                continue
            intersect = np.uint64(0)
            for word in range(bank.shape[1]):
                intersect += _popcount(candidates[row, word] & bank[donor, word])
            union = query_bits + n - intersect
            score = intersect / union if union else 0.
            worst = owners[row, -1]
            if score < minimum or (worst >= 0 and (score < cutoff or (score == cutoff and donor > worst))):
                continue
            slot = k - 1
            while slot > 0:
                previous = owners[row, slot - 1]
                previous_score = scores[row, slot - 1]
                if previous >= 0 and (score < previous_score or (score == previous_score and donor > previous)):
                    break
                owners[row, slot] = owners[row, slot - 1]
                scores[row, slot] = scores[row, slot - 1]
                scans[row, slot] = scans[row, slot - 1]
                slot -= 1
            owners[row, slot] = donor
            scores[row, slot] = score
            scans[row, slot] = donor_scan[donor]
            if owners[row, -1] >= 0:
                cutoff = scores[row, -1]
                prune = np.nextafter(cutoff, -np.inf)
    return owners, scans, scores


def condition_scans(
    owner: np.ndarray, scan: np.ndarray, adduct: np.ndarray, energy: np.ndarray, n_owners: int,
    target_adduct: int, target_energy: float, tolerance: float,
) -> np.ndarray:
    """Select one physical V4 scan per molecule, matching adduct and nearest collision energy.

    Energy values must already use the same calibrated units. Unknown energies share a
    separate lane. The deterministic scan ordinal breaks ties.
    """
    if target_adduct < 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("a measured adduct and nonnegative energy tolerance are required")
    if (owner.ndim != 1 or any(a.shape != owner.shape for a in (scan, adduct, energy))
            or np.any((owner < 0) | (owner >= n_owners)) or np.any(scan < 0)):
        raise ValueError("physical scans must bind valid owners and share one scan axis")
    matched = adduct == target_adduct
    if np.isfinite(target_energy):
        distance = np.abs(energy - target_energy)
        matched &= distance <= tolerance
    else:
        distance = np.zeros_like(energy)
        matched &= np.isnan(energy)
    rows = np.flatnonzero(matched)
    rows = rows[np.lexsort((scan[rows], distance[rows], owner[rows]))]
    distinct, first = np.unique(owner[rows], return_index=True)
    result = np.full(n_owners, -1, dtype=np.int32)
    result[distinct] = scan[rows[first]]
    return result


@njit(cache=True, nogil=True)
def closest_controls(mass, scan, groups, centre, excluded, count):
    """Select nearest controls from finite masses sorted by (precursor, scan).

    Both sides advance in distance order. Visit equal-mass blocks on the
    left in ascending scan order too, so ties match a full lexicographic sort.
    """
    result = np.empty(count, dtype=scan.dtype)
    if not np.isfinite(centre):
        return result[:0]
    right = int(np.searchsorted(mass, centre))
    left_end = right
    left = left_begin = left_end
    written = 0
    while written < count and (left_end > 0 or right < len(mass)):
        if left == left_end and left_end > 0:
            left_begin = int(np.searchsorted(mass, mass[left_end - 1]))
            left = left_begin
        use_left = right == len(mass)
        if left_end > 0 and right < len(mass):
            left_distance = centre - mass[left]
            right_distance = mass[right] - centre
            use_left = left_distance < right_distance or (
                left_distance == right_distance and scan[left] < scan[right]
            )
        if use_left:
            pick = left
            left += 1
            if left == left_end:
                left = left_end = left_begin
        else:
            pick = right
            right += 1
        if groups[pick] in excluded:
            continue
        result[written] = scan[pick]
        written += 1
    return result[:written]


@dataclass(frozen=True)
class NeighbourIndex:
    fingerprint: np.ndarray
    bit_count: np.ndarray
    component: np.ndarray
    fold: np.ndarray
    _order: np.ndarray = field(init=False, repr=False)
    _sorted_bits: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        order = np.argsort(self.bit_count, kind="stable").astype(np.int32)
        object.__setattr__(self, "_order", order)
        object.__setattr__(self, "_sorted_bits", self.bit_count[order])

    def query(
        self, candidates: np.ndarray, scans: np.ndarray, blocked_component: np.ndarray,
        held_fold: np.ndarray, exact_owner: np.ndarray, *, k: int, minimum: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return owner ordinals, scan ordinals and similarities for one acquisition lane.

        Components identify the signed closure of Murcko families and copy roots.
        Outer queries pass their joined component or -1 when the closure has no owner.
        """
        n = len(self.fingerprint)
        if (k < 1 or not 0. < minimum <= 1. or candidates.ndim != 2 or self.fingerprint.ndim != 2
                or self.fingerprint.dtype != np.uint64 or candidates.dtype != np.uint64
                or candidates.shape[1] != self.fingerprint.shape[1]
                or any(a.shape != (n,) for a in (self.bit_count, self.component, self.fold, scans))
                or any(a.shape != (len(candidates),) for a in (blocked_component, held_fold, exact_owner))):
            raise ValueError("invalid guarded fingerprint search coordinates")
        # All candidates in this dispatch share the acquisition lane. Remove
        # owners without a compatible measured scan before the per-candidate search.
        measured = scans[self._order] >= 0
        return _nearest(candidates, self.fingerprint, self.bit_count, self._order[measured], self._sorted_bits[measured],
                        scans, self.component,
                        self.fold, blocked_component, held_fold, exact_owner, k, minimum)
