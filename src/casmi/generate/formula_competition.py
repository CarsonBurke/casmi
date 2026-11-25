"""Measure whether each observed ion distinguishes a formula from its full mass window."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from casmi.generate.formula_score import SIGNAL

FIELDS = ("win_intensity", "positive_gap", "negative_gap", "rare_support", "unexplained", "worst_veto")
WIDTH = len(FIELDS)


@njit(cache=True, parallel=True)
def competition(evidence, peak_off, candidate_off, query_views, arms, weights, lengths):
    """Compare every candidate to its strongest rival at every physical peak.

    The output has one feature block each for full, matched and foreign
    views. An ion contributes only when its best signal exceeds the local
    noise density. Strength and vetoes use linear observed intensity.
    """
    output = np.zeros((len(peak_off) - 1, 3 * WIDTH), dtype=np.float64)
    for q in prange(len(candidate_off) - 1):
        lo, hi = candidate_off[q], candidate_off[q + 1]
        if hi - lo < 2:
            continue
        views = np.zeros(3, np.int64)
        begin, end = query_views[q], query_views[q + 1]
        for v in range(begin, end):
            n = lengths[v]
            if not n:
                continue
            arm = arms[v]
            offset = arm * WIDTH
            linear = np.sum(weights[v, :n] ** 2)
            views[arm] += 1
            worst = np.zeros(hi - lo, np.float64)
            for peak in range(n):
                best, second = 0., 0.
                winner, support = -1, 0
                for c in range(lo, hi):
                    value = evidence[peak_off[c] + v - begin, peak]
                    if value > 1.:
                        support += 1
                    if value > best:
                        second, best, winner = best, value, c
                    elif value > second:
                        second = value
                if not support:
                    continue
                intensity = weights[v, peak] ** 2 / linear
                best_signal = np.log1p(SIGNAL * (best - 1))
                second_signal = np.log1p(SIGNAL * (second - 1))
                for c in range(lo, hi):
                    value = evidence[peak_off[c] + v - begin, peak]
                    signal = np.log1p(SIGNAL * (value - 1))
                    rival = second_signal if c == winner else best_signal
                    gap = signal - rival
                    if gap > 0.:
                        output[c, offset] += intensity
                        output[c, offset + 1] += intensity * gap
                    else:
                        output[c, offset + 2] += intensity * gap
                    if value > 1.:
                        output[c, offset + 3] += intensity / support
                    elif value == 0.:
                        veto = intensity * best_signal
                        output[c, offset + 4] += veto
                        worst[c - lo] = max(worst[c - lo], veto)
            for c in range(lo, hi):
                output[c, offset + 5] += worst[c - lo]
        for arm in range(3):
            if views[arm]:
                first = arm * WIDTH
                output[lo:hi, first : first + WIDTH] /= views[arm]
    return output
