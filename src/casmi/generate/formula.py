"""Catalogue-free neutral formula decomposition for bounded organic compositions."""

from __future__ import annotations

from itertools import product
from math import isfinite

import numpy as np

from casmi.chem import MONOISOTOPIC, hill

HEAVY = ("C", "N", "O", "P", "S")
HALOGENS = ("F", "Cl", "Br", "I")
CAPS = (120, 16, 40, 2, 4)
HALOGEN_CAPS = (4, 2, 2, 1)
H_MASS = MONOISOTOPIC["H"]
RESIDUE_SLACK = 1e-9  # Da, cancels roundoff in modular arithmetic only


class Decomposer:
    """Exact mass lookup over the declared bounds with at most one halogen species.

    Join two heavy-element tables on their mass residues modulo hydrogen. Only
    residue hits can supply an integer hydrogen count in the requested interval.
    """

    def __init__(self, caps: tuple[int, ...] = CAPS, halogen_caps: tuple[int, ...] = HALOGEN_CAPS):
        c, n, o, p, s = caps
        self.cn = np.array(list(product(range(1, c + 1), range(n + 1))), dtype=np.int32).reshape(-1, 2)
        self.cn_mass = self.cn @ np.array([MONOISOTOPIC[e] for e in HEAVY[:2]])
        tails = [(0, 0)] + [(kind, count) for kind, limit in enumerate(halogen_caps)
                            for count in range(1, limit + 1)]
        self.tail = np.array([(o_count, p_count, s_count, kind, count)
                              for o_count, p_count, s_count in product(range(o + 1), range(p + 1), range(s + 1))
                              for kind, count in tails], dtype=np.int32)
        weights = np.array([MONOISOTOPIC[e] for e in HALOGENS])
        self.tail_mass = (self.tail[:, :3] @ np.array([MONOISOTOPIC[e] for e in HEAVY[2:]])
                          + weights[self.tail[:, 3]] * self.tail[:, 4])
        residue = self.tail_mass % H_MASS
        order = np.argsort(residue, kind="stable")
        sorted_residue = residue[order]
        self.residue = np.concatenate((sorted_residue - H_MASS, sorted_residue, sorted_residue + H_MASS))
        self.residue_to_tail = np.tile(order, 3)

    def interval(self, mass: float, tolerance: float) -> list[tuple[str, float]]:
        """All neutral formulas within the inclusive Da window, in residual order."""
        if (not isfinite(mass) or not isfinite(tolerance) or mass <= 0
                or not 0 <= tolerance < H_MASS / 2 - 2 * RESIDUE_SLACK):
            raise ValueError("expected a positive finite mass and a window strictly narrower than a hydrogen atom")
        cn_rows = np.flatnonzero(self.cn_mass <= mass + tolerance)
        center = (mass - self.cn_mass[cn_rows]) % H_MASS
        width = tolerance + RESIDUE_SLACK
        lower = np.searchsorted(self.residue, center - width, side="left")
        upper = np.searchsorted(self.residue, center + width, side="left")
        sizes = upper - lower
        starts = np.cumsum(sizes) - sizes
        cn_rows = np.repeat(cn_rows, sizes)
        offsets = np.arange(len(cn_rows)) + np.repeat(lower - starts, sizes)
        tail_rows = self.residue_to_tail[offsets]
        heavy_mass = self.cn_mass[cn_rows] + self.tail_mass[tail_rows]
        h = np.rint((mass - heavy_mass) / H_MASS).astype(np.int32)
        neutral = heavy_mass + h * H_MASS
        carbon, nitrogen = self.cn[cn_rows].T
        oxygen, phosphorus, sulfur, kind, halogen = self.tail[tail_rows].T
        # Use maximum common valences for P and S. This is only a necessary
        # closed-shell connectivity condition and admits valence isomers.
        twice_dbe = 2 + 2 * carbon + nitrogen + 3 * phosphorus + 4 * sulfur - halogen - h
        valid = np.flatnonzero((h >= 0) & (twice_dbe >= 0) & (twice_dbe % 2 == 0)
                               & (np.abs(neutral - mass) <= tolerance))
        result = []
        for i in valid:
            counts = dict(zip((*HEAVY, "H", HALOGENS[kind[i]]),
                              (carbon[i], nitrogen[i], oxygen[i], phosphorus[i], sulfur[i], h[i], halogen[i]),
                              strict=True))
            result.append((hill(counts), float(neutral[i])))
        return sorted(result, key=lambda item: (abs(item[1] - mass), item[0]))
