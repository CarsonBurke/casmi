"""Once-per-peak occupancy and negative controls for two-boundary recognition."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from casmi.inverse.analog_memory_anchors import PEAKS, _calibrated, ref

NAMES = (
    "primary",
    "chain",
    "ring",
    "secondary",
    "combined",
    "rare",
    "core",
    "side",
    "excess",
    "overlap",
    "secondary_unique",
    "ring_unique",
    "bonds",
    "chain_exposure",
    "ring_exposure",
    "witnesses",
)
BITS = ("primary", "secondary", "combined", "ring", "side")


@njit(cache=True)
def _events(row, peaks, carrier, off, hits, other, values):
    opportunities = 0
    for j in range(off[row], off[row + 1]):
        hit = hits[j]
        p = hit[0]
        peak = peaks[p]
        if not (carrier[p] & 15) or peak[1] <= ref.FRAG_MARGIN or peak[0] <= 0 or peak[3] <= 0:
            continue
        c = 0 if not other else (2 if (hit[1] >> 5) >= 2 else 1)
        quality = _calibrated(hit, peak[0], peak[2])
        values[p, c] = max(quality, values[p, c])
        if quality >= 1 / (1 + 3.5**2) and quality < 1 / (1 + 2.5**2):
            values[p, 3] = 1.0
        opportunities += 1
    return opportunities


@njit(cache=True, parallel=True, nogil=True)
def gather(position, index, peaks, channels, off1, h1, off2, h2, cut_off, exposure, n, width):
    channels_out = np.zeros((n * width, len(NAMES)), np.float32)
    strongest = np.zeros((n * width, PEAKS), np.float32)
    masks = np.zeros((n * width, len(BITS), PEAKS // 8), np.uint8)
    for r in prange(len(index)):
        for j in range(index.shape[1]):
            dest = position[r, j]
            if dest < 0:
                continue
            slot = r * index.shape[1] + j
            a = index[r, j]
            values = np.zeros((PEAKS, 4), np.float64)
            count = _events(slot, peaks[r], channels[r], off1, h1, False, values)
            count += _events(slot, peaks[r], channels[r], off2, h2, True, values)
            result = channels_out[dest]
            result[12] = cut_off[a + 1] - cut_off[a]
            result[13] = exposure[a, 0]
            result[14] = exposure[a, 1]
            result[15] = count
            for p in range(PEAKS):
                first, chain, ring, side = values[p]
                second = max(chain, ring)
                full = max(first, second)
                strongest[dest, p] = full
                for i, v in enumerate((first, second, full, ring, side)):
                    if v >= 0.5:
                        masks[dest, i, p // 8] |= np.uint8(1 << (p % 8))
                weight = math.sqrt(peaks[r, p, 3]) if peaks[r, p, 3] > 0 else 0.0
                result[0] += weight * first
                result[1] += weight * chain
                result[2] += weight * ring
                result[3] += weight * second
                result[4] += weight * full
                result[6] += weight * (full >= 0.5)
                result[7] += weight * side
                result[8] += weight * ((full >= 0.5) - side)
                result[9] += weight * (first >= 0.5 and second >= 0.5)
                result[10] += weight * (first < 0.5 and second >= 0.5)
                result[11] += weight * (first < 0.5 and chain < 0.5 and ring >= 0.5)
    return (
        channels_out.reshape(n, width, len(NAMES)),
        strongest.reshape(n, width, PEAKS),
        masks.reshape(n, width, len(BITS), PEAKS // 8),
    )


def assess(v, second):
    n, width = v.source.index.shape
    if (
        v.position.shape != v.index.shape
        or v.hit_off.shape != second.off.shape
        or len(v.hit_off) != v.index.size + 1
        or len(second.hits) != second.off[-1]
        or len(v.hits) != v.hit_off[-1]
        or not np.array_equal(v.restore(v.index), v.source.index)
        or len(second.exposure) != len(v.cut_off) - 1
        or second.exposure.ndim != 2
        or second.exposure.shape[1] != 2
    ):
        raise ValueError("changed physical occupancy")
    return gather(
        v.position,
        v.index,
        v.values,
        v.channel,
        v.hit_off,
        v.hits,
        second.off,
        second.hits,
        v.cut_off,
        second.exposure,
        n,
        width,
    )


@njit(cache=True, parallel=True, nogil=True)
def normalize(group, live, peaks, primary, secondary, features):
    width = primary.shape[1]
    for i in prange(len(group)):
        count = np.zeros((group.shape[1], PEAKS), np.int32)
        seen = np.zeros(group.shape[1], np.int32)
        cell = np.zeros(group.shape[1], np.int32)
        size = np.zeros(group.shape[1], np.int32)
        n = 0
        power = np.zeros(PEAKS, np.float64)
        total = 0.0
        for p in range(PEAKS):
            v = peaks[i, p]
            if v[0] > 0 and v[1] > ref.FRAG_MARGIN and v[3] > 0:
                power[p] = math.sqrt(v[3])
                total += power[p]
        if total <= 0:
            continue
        for j in range(group.shape[1]):
            if not live[i, j]:
                continue
            t = 0
            while t < n and seen[t] != group[i, j]:
                t += 1
            if t == n:
                seen[t] = group[i, j]
                n += 1
            size[t] += 1
            cell[j] = t
            for p in range(PEAKS):
                best = primary[i, j, p] if j < width else secondary[i, j - width, p]
                count[t, p] += best >= 0.5
        for j in range(group.shape[1]):
            if not live[i, j]:
                continue
            t = cell[j]
            score = 0.0
            for p in range(PEAKS):
                best = primary[i, j, p] if j < width else secondary[i, j - width, p]
                if best >= 0.5:
                    score += power[p] * best * math.log((size[t] + 1) / (count[t, p] + 1))
            features[i, j, 5] = score
            features[i, j, :12] /= total
