"""Bounded synthetic CPU microbenchmarks for V34 slate preparation.

Run with python -m scripts.v34.slate_profile. Timings isolate operations, not
an end-to-end step. Sampling and hashing model potential per-batch costs.
One scan per owner isolates slot and peak permutations from scan selection.
"""

from __future__ import annotations

import json
from statistics import median
from time import thread_time_ns
from types import SimpleNamespace

import numpy as np

from casmi.v34 import serving
from scripts.v34 import slate_inputs, slate_prior, slate_unary
from scripts.v34.slate_response import Partition


def permutations(rng, counts):
    """New position -> old position, independently inside each ragged segment."""
    starts = np.cumsum(counts) - counts
    return np.concatenate([start + rng.permutation(n) for start, n in zip(starts, counts, strict=True)])


def remap(grid, slot_order, peak_order, peak_off):
    """Permute offers and shared measured peaks without sorting the graphs again.

    peak_order indexes packed scans. The returned indices address packed graph observations.
    """
    slot_off, membership = slate_unary.gather(grid["slot_off"], slot_order)
    instance = grid["slot_instance"][membership]
    scan = grid["scan_ids"][instance]
    off, measured = slate_unary.gather(peak_off, scan)
    shift = grid["off"][instance] - peak_off[scan]
    return slot_off, instance, off, peak_order[measured] + np.repeat(shift, np.diff(off))


def _measure(operations, repeats):
    """Warm each path, then interleave samples. Keep checks and setup outside timing."""
    times = {name: [] for name in operations}
    for step in range(repeats + 1):
        for name, operation in operations.items():
            start = thread_time_ns()
            result = operation()
            elapsed = thread_time_ns() - start
            del result
            if step:
                times[name].append(elapsed)
    return {name: median(samples) for name, samples in times.items()}


def profile(slots, peaks, *, repeats=7):
    """Use small, explicit shapes. A repeated graph exercises many-to-one membership."""
    slots, peaks = np.asarray(slots), np.asarray(peaks)
    if not (
        slots.ndim == 1
        and 0 < slots.size <= 64
        and peaks.shape == slots.shape
        and slots.dtype.kind in "iu"
        and peaks.dtype.kind in "iu"
        and np.all((slots >= 1) & (slots <= 128))
        and np.all(peaks <= 48)
        and np.all(peaks >= 0)
        and 1 <= repeats <= 31
    ):
        raise ValueError("Expected 1–64 scans, 1–128 slots and 0–48 peaks per scan, 1–31 repeats")
    slots, peaks = slots.astype(np.int64), peaks.astype(np.int64)
    rng = np.random.default_rng(34)
    scans = np.arange(len(slots))
    owner = np.repeat(scans, slots)
    rows = permutations(rng, slots) - np.repeat(slots.cumsum() - slots, slots)
    if slots[0] > 1:
        rows[1] = rows[0]
    formula = rows % 4
    valid = np.ones(len(rows), bool)
    prior = rng.standard_normal(len(rows))

    def schedule():
        return slate_inputs.schedule(owner, rows, scans, len(scans))

    def partition():
        return Partition(valid, owner, formula)

    grid = schedule()
    grid["off"] = np.r_[0, peaks[grid["scan_ids"]].cumsum()]
    peak_off = np.r_[0, peaks.cumsum()]
    slot_order, peak_order = permutations(rng, slots), permutations(rng, peaks)
    groups = partition()
    mass = groups.log_mass(prior)
    reordered = Partition(valid, owner[slot_order], formula[slot_order])
    np.testing.assert_allclose(
        mass[groups.group[slot_order]],
        reordered.log_mass(prior[slot_order])[reordered.group],
        atol=1e-12,
        rtol=1e-13,
    )
    obs = rng.standard_normal((grid["off"][-1], 16), dtype=np.float32)
    _, instance, _, take = remap(grid, slot_order, peak_order, peak_off)
    np.testing.assert_array_equal(grid["rows"][instance], rows[slot_order])
    np.testing.assert_array_equal(grid["scan_ids"][instance], owner[slot_order])
    # Forward returns graph-major keys. Verify the independent scan-major schedule
    # restores the same memberships, including duplicate offers and shared graphs.
    order = np.lexsort((grid["scan_ids"], grid["rows"]))
    forward = SimpleNamespace(scan_ids=grid["scan_ids"][order], rows=grid["rows"][order])
    ids, requested = owner[slot_order], rows[slot_order]

    def restore():
        return serving.restore(forward, ids, requested, len(scans))

    np.testing.assert_array_equal(order[restore()], instance)
    operations = {
        "restore": restore,
        "scan_sort": lambda: np.lexsort((forward.rows, forward.scan_ids)),
        "sample_slots": lambda: permutations(rng, slots),
        "sample_peaks": lambda: permutations(rng, peaks),
        "schedule": schedule,
        "reuse_schedule": lambda: grid["slot_instance"][slot_order],
        "partition": partition,
        "log_mass": lambda: groups.log_mass(prior)[groups.group[slot_order]],
        "reuse_mass": lambda: mass[groups.group[slot_order]],
        "remap": lambda: remap(grid, slot_order, peak_order, peak_off),
        "gather_obs": lambda: obs[take],
        "sha256_obs": lambda: slate_prior.sha(obs),
    }
    return {
        "slots": slots.tolist(),
        "peaks": peaks.tolist(),
        "instances": len(grid["rows"]),
        "obs_bytes": obs.nbytes,
        "output_bytes": len(take) * 16 * obs.itemsize,
        "padded_bytes": len(scans) * int(slots.max()) * int(peaks.max()) * 16 * obs.itemsize,
        "repeats": repeats,
        "median_thread_ns": _measure(operations, repeats),
    }


if __name__ == "__main__":
    for widths, counts in (
        ([64] * 4, [48] * 4),
        ([64] * 4, [0, 48, 17, 1]),
        ([1, 7, 32, 64], [0, 48, 17, 1]),
    ):
        print(json.dumps(profile(widths, counts)))
