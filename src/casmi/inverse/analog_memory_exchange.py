"""Per-candidate spectral support under each feasible hydrogen-transfer channel."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from casmi.inverse.analog_memory_anchors import PEAKS, _calibrated, _signed, ref

NAMES = (
    "direct",
    "loss",
    "both",
    "k1_h0",
    "k1_h1",
    "k1_h2plus",
    "k2_h0",
    "k2_h1",
    "k2_h2plus",
    "h_add",
    "h_remove",
    "proton",
    "nonproton",
    "isotope",
    "primary_only",
    "ambiguous",
)


@njit(cache=True)
def _events(slot, peaks, channel, offset, hits, isotopes, second, best):
    """Score each channel against the same measured peak. Summed channels can overlap."""
    for r in range(offset[slot], offset[slot + 1]):
        hit = hits[r]
        p = hit[0]
        ion = peaks[p]
        if not (channel[p] & 15) or ion[0] <= 0 or ion[1] <= ref.FRAG_MARGIN or ion[3] <= 0:
            continue
        shift = (np.int32(hit[1]) & 15) - 6 if second else (np.int32(hit[3]) & 7) - 4
        nonproton = bool((hit[1] & 16) if second else (hit[3] & 8))
        strength = _calibrated(hit, ion[0], ion[2])
        # Unadjusted product residual and complement residual. The latter
        # includes both peak and precursor measurement variances.
        direct = _signed(hit, 4)
        loss = _signed(hit, 6)
        sigma = 10000 + 0.25 * ion[0] * ion[0]
        sigma_loss = sigma + 10000 + 0.25 * ion[2] * ion[2]
        direct_fit = sigma / (sigma + direct * direct)
        loss_fit = sigma_loss / (sigma_loss + loss * loss)
        best[p, 0] = max(best[p, 0], direct_fit)
        best[p, 1] = max(best[p, 1], loss_fit)
        best[p, 2] = max(best[p, 2], min(direct_fit, loss_fit))
        column = (6 if second else 3) + min(abs(shift), 2)
        best[p, column] = max(best[p, column], strength)
        if shift:
            column = 9 if shift > 0 else 10
            best[p, column] = max(best[p, column], strength)
        column = 12 if nonproton else 11
        best[p, column] = max(best[p, column], strength)
        if isotopes[r] > 0:
            best[p, 13] = max(best[p, 13], strength)
        if channel[p] & 16:
            best[p, 15] = max(best[p, 15], strength)


@njit(cache=True, parallel=True, nogil=True)
def measure(position, peaks, channels, off1, hits1, iso1, off2, hits2, iso2, n, width):
    features = np.zeros((n * width, len(NAMES)), np.float32)
    for r in prange(len(position)):
        weight = np.zeros(PEAKS, np.float64)
        norm = 0.0
        for p in range(PEAKS):
            v = peaks[r, p]
            if v[0] > 0 and v[1] > ref.FRAG_MARGIN and v[3] > 0:
                weight[p] = math.sqrt(v[3])
                norm += weight[p]
        if not norm:
            continue
        weight /= norm
        best = np.empty((PEAKS, len(NAMES)), np.float64)
        for j in range(position.shape[1]):
            dest = position[r, j]
            if dest < 0:
                continue
            best.fill(0)
            slot = r * position.shape[1] + j
            _events(slot, peaks[r], channels[r], off1, hits1, iso1, False, best)
            _events(slot, peaks[r], channels[r], off2, hits2, iso2, True, best)
            for p in range(PEAKS):
                if not weight[p]:
                    continue
                a = max(best[p, 3], best[p, 4], best[p, 5])
                b = max(best[p, 6], best[p, 7], best[p, 8])
                best[p, 14] = max(0.0, a - b)
                for k in range(len(NAMES)):
                    features[dest, k] += weight[p] * best[p, k]
    return features.reshape(n, width, len(NAMES))


def assess(primary, secondary):
    if (
        primary.values.shape[1] != PEAKS
        or not np.array_equal(primary.restore(primary.index), primary.source.index)
        or primary.hit_off.shape != secondary.off.shape
        or len(primary.hit_off) != primary.index.size + 1
        or not (len(primary.hits) == len(primary.isotope) == primary.hit_off[-1])
        or not (len(secondary.hits) == len(secondary.isotope) == secondary.off[-1])
    ):
        raise ValueError("unmatched physical projection")
    return measure(
        primary.position,
        primary.values,
        primary.channel,
        primary.hit_off,
        primary.hits,
        primary.isotope,
        secondary.off,
        secondary.hits,
        secondary.isotope,
        *primary.source.index.shape,
    )
