"""Build CPU indices once for a resident V35 slate dataset."""

from __future__ import annotations

import operator

import numpy as np

WIDTHS = (2, 4, 6, 8, 12, 16, 24, 32, 48)


def _vector(values, name):
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a vector of integers")
    return a.astype(np.int64, copy=False)


def _axes(start, ion_off):
    start = _vector(start, "start")
    ion_off = _vector(ion_off, "ion_off")
    if not len(start) or not len(ion_off) or start[0] or ion_off[0] or start[-1] != len(ion_off) - 1:
        raise ValueError("expected zero-based CSR offsets including terminal lengths")
    return start, ion_off


def _pack(ids, width, peaks, budget):
    """Take the longest feasible prefix of each suffix, using the actual maximum K."""
    batches = []
    tokens = slots = 0
    sizes = np.arange(1, min(len(ids), budget) + 1)
    while len(ids):
        end = min(len(ids), budget // width[ids[0]])
        costs = np.maximum.accumulate(width[ids[:end]]) * sizes[:end]
        count = costs.searchsorted(budget, side="right")
        batch, ids = ids[:count], ids[count:]
        batches.append(batch)
        slots += costs[count - 1]
        tokens += costs[count - 1] * peaks[batch].max()
    return (len(batches), tokens, slots), batches


def plan(start, ion_off, budget=2048) -> list[np.ndarray]:
    """Minimize steps per width bucket, breaking ties by padded peak then slot cost.

    The budget counts candidate slots including padding (batch size times max K).
    Sorting by decreasing K admits a minimum-step packing. Given any feasible
    packing, sort its batches by decreasing maximum K. Filling the same capacities
    with the sorted owners never raises a maximum, and taking the longest feasible
    prefix cannot require more steps. Also try prioritizing peak lengths when it
    reduces padding at the same step count. Equal shapes keep their source order.
    """
    start, ion_off = _axes(start, ion_off)
    budget = operator.index(budget)
    width = np.diff(start)
    if budget < 1 or np.any((width < 1) | (width > min(42, budget))):
        raise ValueError("require 1 to 42 candidates per owner within the slot budget")
    length = np.diff(ion_off)
    peaks = length[start[:-1]]
    if np.any((peaks < 0) | (peaks > 48)) or not np.array_equal(length, np.repeat(peaks, width)):
        raise ValueError("each owner's candidates need equal counts of 0 to 48 peaks")
    peaks = np.maximum(peaks, 1)
    groups = np.searchsorted(WIDTHS, width)
    result = []
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group).astype(np.int64, copy=False)
        w, p = width[ids], peaks[ids]
        # Descending width is the step floor. Different placements of the
        # residual batch can save substantial padding with sparse scans.
        best, batches = _pack(ids[np.lexsort((-p, -w))], width, peaks, budget)
        if best[0] > 1 and best[1] > w @ p:
            for keys in ((-w, -p), (-w, p)):
                cost, trial = _pack(ids[np.lexsort(keys)], width, peaks, budget)
                if cost < best:
                    best, batches = cost, trial
        result.extend(batches)
    return result


def boundaries(start, ion_off, owners):
    """Return global slot [B,K] and peak [B,K,P] indices with -1 for every padding cell.

    Only visit these owners. K and P are local maxima with one masked peak column
    for a batch without observed peaks. Owners retain the caller's order.
    """
    start, ion_off = _axes(start, ion_off)
    owners = _vector(owners, "owners")
    if np.any((owners < 0) | (owners >= len(start) - 1)):
        raise ValueError("owner outside the dataset")
    lo, hi = start[owners], start[owners + 1]
    width = hi - lo
    if np.any((lo < 0) | (hi > start[-1]) | (width < 1) | (width > 42)):
        raise ValueError("invalid candidate range")
    slots = lo[:, None] + np.arange(width.max(initial=0))
    padded = slots >= hi[:, None]
    # A short final slate may end at the last physical address. Substitute
    # its own first slot before indexing either side of the ion CSR.
    valid_slot = np.where(padded, lo[:, None], slots)
    first = ion_off[valid_slot]
    length = ion_off[valid_slot + 1] - first
    if np.any((first < 0) | (length < 0) | (length > 48) | (length != length[:, :1])):
        raise ValueError("each owner's candidates need equal counts of 0 to 48 peaks")
    offset = np.arange(length.max(initial=1))
    peaks = first[..., None] + offset
    np.copyto(peaks, -1, where=offset >= length[:, :1, None])
    slots[padded] = -1
    peaks[padded] = -1
    return slots, peaks
