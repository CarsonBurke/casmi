"""Candidate-local physical evidence shared between conditional fit and evaluation."""

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_MASSES
from scripts.discovery.attachment_rank_evidence import observed

WIDTH = 10
N_FEATURES = WIDTH * 4 + 4


def measurements(scans):
    """Same raw peak projection as site localization. No other arm or acquisition."""
    mz, w, kind, off = observed(scans, scans)
    return mz, w[:, 0].copy(), kind, off


@njit(cache=True, nogil=True)
def features(paths, spectrum):
    """Marginal coverage at each depth, giving a single vote to repeated explanations."""
    mz, weights, kind, off = spectrum
    out = np.zeros(N_FEATURES)
    marks = np.zeros((2, len(mz)), np.int64)
    fidelity = np.zeros((2, len(mz)))
    for word in paths:
        d = word & 1
        k = 1 + d
        props = word & 30
        out[4 * WIDTH + d * 2] += 1
        out[4 * WIDTH + d * 2 + 1] += (props & 2) > 0
        for h in range(-1, 2):
            expected = (word >> 8) * 1e-6 + h * k * ELEMENT_MASSES[1]
            tol = max(0.005, expected * 15e-6)
            start = max(0, int((expected - tol) * 20))
            end = min(len(off) - 1, int((expected + tol) * 20) + 1)
            if start >= end:
                continue
            for p in range(off[start], off[end]):
                err = abs(mz[p] - expected) / tol
                if err <= 1.0:
                    marks[d, p] |= props | (32 if h == 0 else 64 if h > 0 else 128)
                    fidelity[d, p] = max(fidelity[d, p], 1 - err)
    for d in range(2):
        for p in range(len(mz)):
            flags = marks[d, p]
            if not flags:
                continue
            w = weights[p]
            j = WIDTH * (2 * d + kind[p])
            out[j] += 1
            out[j + 1] += w
            out[j + 2] += w * w
            out[j + 3] = max(out[j + 3], w)
            out[j + 4] += w * fidelity[d, p]
            out[j + 5] += w * bool(flags & 2)
            out[j + 6] += w * bool(flags & 4)
            out[j + 7] += w * bool(flags & 8)
            out[j + 8] += w * bool(flags & 16)
            out[j + 9] += w * bool(flags & 32)
    return np.arcsinh(out)
