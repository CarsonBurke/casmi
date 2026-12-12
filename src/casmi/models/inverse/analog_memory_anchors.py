"""Candidate-only controls for transfer of a reference-measured fragment."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from casmi.inverse.analog_memory import PEAKS, ref

NAMES = (
    "anchor_power",
    "anchor_count",
    "anchor_sqrt",
    "anchor_reliable",
    "anchor_distinct",
    "anchor_specific",
)
WIDTH = len(NAMES)


@njit(inline="always", cache=True)
def _signed(hit, j):
    raw = np.int32(hit[j]) + 256 * np.int32(hit[j + 1])
    return raw - 65536 if raw >= 32768 else raw


@njit(inline="always", cache=True)
def _calibrated(hit, mz, parent):
    # Same residual and variances as the fixed cleavage inputs, in 10 μDa.
    direct = _signed(hit, 4)
    loss = _signed(hit, 6)
    ratio = np.float64(mz) / parent
    error = direct - ratio * (direct + loss)
    variance = 10000 + 0.25 * mz * mz + ratio * ratio * (10000 + 0.25 * parent * parent)
    return variance / (variance + error * error)


@njit(cache=True)
def _one(i, index, values, offsets, hits, result):
    k = index.shape[1]
    active = 0
    intensity = 0.0
    intensity_root = 0.0
    peaks = 0
    weights = np.zeros(PEAKS, np.float64)
    for p in range(PEAKS):
        v = values[i, p]
        if v[0] > 0 and v[1] > ref.FRAG_MARGIN and v[3] > 0:
            weights[p] = v[3]
            intensity += v[3]
            intensity_root += math.sqrt(v[3])
            peaks += 1
    if peaks == 0:
        return
    # A peak contributes once per drawing even when both orientations
    # and several symmetrically placed cuts are possible.
    occurrence = np.zeros(PEAKS, np.int32)
    seen = np.zeros((k, PEAKS), np.uint16)
    reliability = np.zeros((k, PEAKS), np.float32)
    for c in range(k):
        if index[i, c] <= 0:
            continue
        active += 1
        j = i * k + c
        for pos in range(offsets[j], offsets[j + 1]):
            h = hits[pos]
            p = h[0]
            if not weights[p]:
                continue
            if seen[c, p] == 0:
                occurrence[p] += 1
            seen[c, p] += 1
            confidence = _calibrated(h, values[i, p, 0], values[i, p, 2])
            reliability[c, p] = max(reliability[c, p], confidence)
    # If all candidates share a peak it supplies no differential support.
    # Unexplained measurements cannot be allocated to a candidate.
    idf = np.zeros(PEAKS, np.float64)
    scale = 0.0
    for p in range(PEAKS):
        if 0 < occurrence[p] < active:
            idf[p] = math.sqrt(weights[p]) * math.log((active + 1) / (occurrence[p] + 1))
            scale += idf[p]
    total = np.empty(WIDTH, np.float64)
    for c in range(k):
        if index[i, c] <= 0:
            continue
        total[:] = 0
        for p in range(PEAKS):
            if seen[c, p] == 0:
                continue
            power = weights[p]
            r = math.sqrt(power)
            score = r * reliability[c, p]
            total[0] += power
            total[1] += 1
            total[2] += r
            total[3] += score
            total[4] += score / math.sqrt(seen[c, p])
            total[5] += idf[p] * reliability[c, p]
        result[c, 0] = total[0] / intensity
        result[c, 1] = total[1] / peaks
        result[c, 2:5] = total[2:5] / intensity_root
        if scale > 0:
            result[c, 5] = total[5] / scale


@njit(cache=True, parallel=True)
def _measure(ids, index, values, off, hits):
    out = np.zeros((len(ids), index.shape[1], WIDTH), np.float32)
    for n in prange(len(ids)):
        _one(ids[n], index, values, off, hits, out[n])
    return out


def measure(ids, graph):
    if (
        ids.ndim != 1
        or ids.dtype.kind != "i"
        or np.any(ids < 0)
        or np.any(ids >= len(graph.index))
        or graph.values.shape != (len(graph.index), PEAKS, 16)
        or graph.hit_off.shape != (graph.index.size + 1,)
        or graph.hits.shape != (graph.hit_off[-1], 8)
    ):
        raise ValueError("invalid candidate or observation pointers")
    return _measure(ids, graph.index, graph.values, graph.hit_off, graph.hits)
