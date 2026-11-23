"""Packed Morgan bit operations shared by the isomer and guided seed readers."""

import numpy as np
from numba import njit


@njit(inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(inline="always")
def _bits(a):
    n = np.uint64(0)
    for w in range(a.shape[0]):
        n += _popcount(a[w])
    return n


@njit(inline="always")
def _similarity(a, a_bits, fp, r):
    inter, bits = np.uint64(0), np.uint64(0)
    for w in range(a.shape[0]):
        b = fp[r, w]
        inter += _popcount(a[w] & b)
        bits += _popcount(b)
    union = a_bits + bits - inter
    return inter / union if union else 0.0
