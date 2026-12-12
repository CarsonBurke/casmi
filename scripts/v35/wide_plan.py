"""Opt-in V35 inference batches for Direct shortlists enlarged by cutoff ties.

The signed training planner and all fits stay unchanged. One owner here is
one acquisition with distinct drawings, after Forward deduplication.
"""

from __future__ import annotations

import numpy as np

from scripts.v35 import choice_plan

DEFAULT_BUDGET = 2048
SIGNED_WIDTH = 42


def _budget(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not 1 <= int(value) <= np.iinfo(np.int64).max
    ):
        raise ValueError("slot budget must be a positive integer")
    return int(value)


def plan(start, ion_off, budget=DEFAULT_BUDGET):
    """Plan whole scans within a padded slot budget (batch size times max K).

    Preserve the signed width buckets through 42, even in mixed rosters. Keep
    the same padding objective above 42, extending the 32/48/64 pattern.
    """
    budget = _budget(budget)
    start, off = choice_plan._axes(start, ion_off)
    width = np.diff(start)
    if np.any((width < 1) | (width > budget)):
        raise ValueError("each scan must have at least one candidate and fit the slot budget")
    maximum = int(width.max(initial=0))
    if maximum <= SIGNED_WIDTH:
        return choice_plan.plan(start, off, budget)

    length = np.diff(off)
    peaks = length[start[:-1]]
    if np.any((peaks < 0) | (peaks > 48)) or not np.array_equal(length, np.repeat(peaks, width)):
        raise ValueError("each scan's candidates need equal counts of 0 to 48 peaks")
    peaks = np.maximum(peaks, 1)
    limits = [*choice_plan.WIDTHS[:-1], SIGNED_WIDTH, 48, 64]
    while limits[-1] < maximum:
        limits.extend((limits[-1] * 3 // 2, limits[-1] * 2))
    groups = np.searchsorted(limits, width)
    batches = []
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group).astype(np.int64, copy=False)
        w, p = width[ids], peaks[ids]
        # Same three stable orders as the signed planner. _pack charges the
        # actual padded width and never splits an acquisition.
        best, chosen = choice_plan._pack(ids[np.lexsort((-p, -w))], width, peaks, budget)
        if best[0] > 1 and best[1] > w @ p:
            for keys in ((-w, -p), (-w, p)):
                cost, trial = choice_plan._pack(ids[np.lexsort(keys)], width, peaks, budget)
                if cost < best:
                    best, chosen = cost, trial
        batches.extend(chosen)
    return batches


def boundaries(start, ion_off, owners, *, budget=DEFAULT_BUDGET):
    """Gather global slot and ion indices. Charge padding before allocation."""
    budget = _budget(budget)
    start, off = choice_plan._axes(start, ion_off)
    ids = choice_plan._vector(owners, "owners")
    if np.any((ids < 0) | (ids >= len(start) - 1)) or len(np.unique(ids)) != len(ids):
        raise ValueError("expected distinct in-range scan indices")
    lo, hi = start[ids], start[ids + 1]
    if np.any((lo < 0) | (hi > start[-1]) | (hi <= lo)):
        raise ValueError("invalid candidate range")
    maximum = int((hi - lo).max(initial=0))
    if len(ids) * maximum > budget:
        raise ValueError("padded batch exceeds slot budget")
    if maximum <= SIGNED_WIDTH:
        return choice_plan.boundaries(start, off, ids)

    slots = lo[:, None] + np.arange(maximum)
    padded = slots >= hi[:, None]
    safe = np.where(padded, lo[:, None], slots)
    first = off[safe]
    length = off[safe + 1] - first
    if np.any((first < 0) | (length < 0) | (length > 48) | (length != length[:, :1])):
        raise ValueError("each scan's candidates need equal counts of 0 to 48 peaks")
    column = np.arange(length.max(initial=1))
    ions = first[..., None] + column
    ions[column >= length[..., None]] = -1
    slots[padded] = -1
    ions[padded] = -1
    return slots, ions


def prepare(data, device, *, training=False, budget=DEFAULT_BUDGET):
    """Inference-only substitute for train.prepare after live_model._check.

    The live caller still validates finite evidence and model provenance.
    A width over budget fails before any device allocation.
    """
    import torch

    from scripts.v35 import features, train

    if training is not False or data.keys() != {"start", "ion_off", "global", "obs"}:
        raise ValueError("expected inference fields only")
    budget = _budget(budget)
    start, off = choice_plan._axes(data["start"], data["ion_off"])
    if data["obs"].shape != (off[-1], 16) or data["global"].shape != (start[-1], 4):
        raise ValueError("unaligned physical slots")
    if budget == train.BUDGET and np.diff(start).max(initial=0) <= SIGNED_WIDTH:
        return train.prepare(data, device, training=False)
    batches = []
    scans = plan(start, off, budget)
    obs = torch.as_tensor(data["obs"], device=device)
    g = torch.as_tensor(data["global"], device=device)
    if not len(obs):
        obs = obs.new_zeros(1, 16)
    for ids in scans:
        slots, peaks = boundaries(start, off, ids, budget=budget)
        i = torch.as_tensor(slots, device=device)
        p = torch.as_tensor(peaks, device=device)
        valid = i >= 0
        args = features.normalize(obs[p.clamp_min(0)], g[i.clamp_min(0)], valid, p >= 0)
        batches.append(train.Batch(*args, valid, slots, None))
    return batches
