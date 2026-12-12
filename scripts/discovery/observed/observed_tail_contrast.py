"""Candidate-specific support in unanchored recurrent components.

Bits of passband() are fixed across candidate and shift. Direct and loss
residuals use the measured-minus-predicted sign. Their sum is conserved
by both symmetric displacement controls. No scores or labels are required.
"""

from __future__ import annotations

import numpy as np
from numba import njit

SHIFT = 0.0112334
FIELDS = (
    "broad",
    "direct",
    "joint",
    "plus",
    "minus",
    "cal_direct",
    "cal_joint",
    "cal_plus",
    "cal_minus",
    "direct_plus",
    "direct_minus",
    "cal_direct_plus",
    "cal_direct_minus",
)


@njit(cache=True, inline="always")
def _ticks(hit, first):
    value = np.int32(hit[first]) + 256 * np.int32(hit[first + 1])
    return (value if value < 32768 else value - 65536) * 1e-5


@njit(cache=True, inline="always")
def passband(hit, m, pmz, product_correction=0.0, parent_correction=0.0):
    """Return uint16 response bits on one K1/K2 byte row, using corrections in Da."""
    direct = _ticks(hit, 4)
    loss = _ticks(hit, 6)
    dx = 5e-6 * m
    lx = 5e-6 * np.sqrt(m * m + pmz * pmz)
    code = 1
    for adjusted in range(2):
        d = direct - adjusted * product_correction
        c = loss - adjusted * (parent_correction - product_correction)
        if abs(d) <= dx:
            code |= 1 << (1 + 4 * adjusted)
            if abs(c) <= lx:
                code |= 1 << (2 + 4 * adjusted)
        if abs(d + SHIFT) <= dx:
            code |= 1 << (9 + 2 * adjusted)
            if abs(c - SHIFT) <= lx:
                code |= 1 << (3 + 4 * adjusted)
        if abs(d - SHIFT) <= dx:
            code |= 1 << (10 + 2 * adjusted)
            if abs(c + SHIFT) <= lx:
                code |= 1 << (4 + 4 * adjusted)
    return np.uint16(code)
