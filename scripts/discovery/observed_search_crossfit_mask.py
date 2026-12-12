"""Invert the elemental incidence across 64 live precursor formulas at a time.

Only the order of work changes. Products are visited in the original increasing
mixed-radix order for every parent, preserving the order of first witnesses.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.inverse import observed_search_lattice as base


@njit(cache=True)
def _masks(atoms, trust):
    width, height = atoms.shape
    masks = np.zeros((height, np.max(atoms) + 4), np.uint64)
    unsaturation = np.zeros(width, np.int32)
    for row in range(width):
        if trust[row] == 0:
            continue
        bit = np.uint64(1) << np.uint64(row)
        for j in range(height):
            n = atoms[row, j]
            masks[j, n] |= bit
            unsaturation[row] += n * base.VALENCE[j]
    for j in range(height):
        for k in range(masks.shape[1] - 2, -1, -1):
            masks[j, k] |= masks[j, k + 1]
    return masks, unsaturation
