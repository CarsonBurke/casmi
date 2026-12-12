"""Reconstruct approved physical spans and certify their archived measurements."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import process_time

import numpy as np
from numba import njit

from casmi.data import corpus
from scripts.discovery import prospective_streaming as stream
from scripts.discovery.prospective_frame import require

# Per-scan audit columns. Intensity is in original base-normalized units.
POS, HIGH, FAR, TAIL, TOTAL, HIGH_I, FAR_I, TAIL_I, LEAD, EDIT, IGNORED = range(11)


@njit(cache=True)
def _audit(rows, mass, old_off, old_mz, old_power, off, mz, power, clean_off, clean_mz, clean_power):
    """Require exact replay of archival cleaning. Keep only changed spans."""
    details = np.zeros((len(rows), 11), np.float64)
    start = np.full(len(rows), -1, np.int64)
    x = np.empty(len(mz), np.float64)
    y = np.empty(len(power), np.float32)
    width = 0
    for ordinal, row in enumerate(rows):
        first, end = old_off[row], old_off[row + 1]
        a, b = clean_off[ordinal], clean_off[ordinal + 1]
        if b - a != end - first or b == a:
            raise ValueError("archived peak count mismatch")
        best = first
        for i in range(end - first):
            if old_mz[first + i] != clean_mz[a + i] or old_power[first + i] != clean_power[a + i]:
                raise ValueError("archived peaks differ")
            if old_power[first + i] > old_power[best]:
                best = first + i
        stop = width
        summary = details[ordinal]
        sorted_ = True
        for p in range(off[ordinal], off[ordinal + 1]):
            u = mz[p]
            w = np.float32(power[p])
            if u <= 0 or not np.isfinite(u) or w <= 0 or not np.isfinite(w):
                summary[IGNORED] += 1
                continue
            if stop > width and u < x[stop - 1]:
                sorted_ = False
            x[stop] = u
            y[stop] = w
            stop += 1
        if stop <= width:
            raise ValueError("no positive ions")
        if not sorted_:
            order = np.argsort(x[width:stop], kind="mergesort")
            x[width:stop] = x[width:stop][order]
            y[width:stop] = y[width:stop][order]
        biggest = width
        different = stop - width != end - first
        for p in range(width, stop):
            if not different:
                i = first + p - width
                different = x[p] != old_mz[i] or y[p] != old_power[i]
            if y[p] > y[biggest]:
                biggest = p
            summary[TOTAL] += y[p]
            if x[p] > mass[row] + corpus.ABOVE_PRECURSOR:
                summary[HIGH] += 1
                summary[HIGH_I] += y[p]
                if x[p] > mass[row] + 2.2:
                    summary[FAR] += 1
                    summary[FAR_I] += y[p]
        eligible = stop - width - int(summary[HIGH])
        removed = max(0, eligible - corpus.MAX_PEAKS)
        if eligible - removed != end - first:
            raise ValueError("raw and clipped views disagree")
        summary[POS] = stop - width
        summary[TAIL] = removed
        if removed:
            # Sorting for identification is unnecessary. A single partition
            # yields the exact total even across tied tail intensities.
            values = np.partition(y[width : width + eligible], removed - 1)
            for p in range(removed):
                summary[TAIL_I] += values[p]
        summary[LEAD] = x[biggest] != old_mz[best]
        if different:
            summary[EDIT] = 1.0
            start[ordinal] = width
            width = stop
    return details, start, x[:width], y[:width]


def audit(batch, rows, raw):
    clipped = corpus.clean_peaks(*raw, batch.precursor_mz[rows])
    return _audit(rows, batch.precursor_mz, batch.peak_off, batch.mz, batch.intensity, *raw, *clipped)


@dataclass(slots=True)
class Overlay:
    details: np.ndarray
    location: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray
    profile: dict


def collect(batch, axis, directory):
    """Stage only modified and explicitly approved acquisitions in source order."""
    x_path = directory / "mass"
    y_path = directory / "power"
    location = np.full(len(batch), -1, np.int64)
    details = np.zeros((len(batch), 11), np.float64)
    count = 0
    raw = 0
    t0 = process_time()
    profile = {}
    with x_path.open("xb") as x, y_path.open("xb") as y:
        for first, piece in stream.batches():
            active = axis[first : first + len(piece)]
            take = np.flatnonzero(active >= 0)
            if not len(take):
                continue
            # Select explicit physical ordinals before extracting any values.
            rows = active[take]
            positive = stream.read(piece.take(take))
            stats, source, mass, power = audit(batch, rows, positive)
            details[rows] = stats
            location[rows] = np.where(source >= 0, source + count, -1)
            mass.tofile(x)
            power.tofile(y)
            count += len(mass)
            raw += len(take)
            if not profile and raw >= len(batch) // 32:
                profile.update(scans=raw, cpu=process_time() - t0)
                print("Stream profile", profile, flush=True)
    require(raw == (axis >= 0).sum() and count > 0, "incomplete physical projection")
    require(
        (details[:, POS] > 0).sum() == raw
        and np.array_equal(details[:, EDIT] != 0, location >= 0)
        and count == int(details[location >= 0, POS].sum()),
        "lost raw replacement",
    )
    return Overlay(
        details,
        location,
        np.memmap(x_path, mode="r", dtype=np.float64, shape=(count,)),
        np.memmap(y_path, mode="r", dtype=np.float32, shape=(count,)),
        dict(sample=profile, scans=raw, staged=count, cpu=process_time() - t0),
    )


@njit(cache=True)
def _gather(rows, lengths, off, oldx, oldy, loc, newx, newy):
    widths = np.zeros(len(rows) + 1, np.int64)
    for i, j in enumerate(rows):
        widths[i + 1] = int(lengths[j]) if loc[j] >= 0 else off[j + 1] - off[j]
    stages = np.cumsum(widths)
    x = np.empty(stages[-1], np.float64)
    y = np.empty(stages[-1], np.float32)
    for i, j in enumerate(rows):
        if loc[j] >= 0:
            start = loc[j]
            for k in range(stages[i], stages[i + 1]):
                x[k], y[k] = newx[start], newy[start]
                start += 1
        else:
            start = off[j]
            for k in range(stages[i], stages[i + 1]):
                x[k], y[k] = oldx[start], oldy[start]
                start += 1
    return stages, x, y


def gather(batch, overlay, owners):
    """Correct full owners. Preserve external suffix and unchanged siblings byte-for-byte."""
    begin = batch.owner_offsets
    widths = begin[owners + 1] - begin[owners]
    offsets = np.r_[np.int64(0), np.cumsum(widths)]
    scans = np.arange(offsets[-1]) + np.repeat(begin[owners] - offsets[:-1], widths)
    starts, x, y = _gather(
        scans,
        overlay.details[:, POS],
        batch.peak_off,
        batch.mz,
        batch.intensity,
        overlay.location,
        overlay.mz,
        overlay.intensity,
    )
    aligned = ("scan", "mol_id", "precursor_mz", "adduct_id", "lib_id", "domain_id", "high_res", "ce")
    return replace(
        batch,
        **{key: getattr(batch, key)[scans] for key in aligned},
        peak_off=starts,
        owner_offsets=offsets,
        mz=x,
        intensity=y,
    )
