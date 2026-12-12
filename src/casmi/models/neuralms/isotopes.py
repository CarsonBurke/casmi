"""Resolved natural-abundance C, S, Cl and Br isotope sticks through nominal M+4.

Each column is a distinct isotope composition with its exact mass defect.
Higher orders retain their probability in the unobserved outcome of the
likelihood. Isotope weights depend on the integral formula, not the network.
"""
from __future__ import annotations

from itertools import product
from math import factorial

import torch
from torch import nn

from casmi.chem import ELEMENT_INDEX
from casmi.forward.isotopes import NUCLIDES

SYMBOLS = ("C", "S", "Cl", "Br")
ISOTOPES = {**NUCLIDES, "S": (*NUCLIDES["S"], (35.96708071, 0.0001))}


def _patterns():
    species = []
    for i, symbol in enumerate(SYMBOLS):
        (mass, light), *heavy = ISOTOPES[symbol]
        species.extend((i, round(m - mass), m - mass, p / light) for m, p in heavy)
    rows = []
    for counts in product(*(range(4 // k + 1) for _, k, _, _ in species)):
        order = sum(n * k for n, (_, k, _, _) in zip(counts, species, strict=True))
        if order > 4:
            continue
        required = [0] * len(SYMBOLS)
        shift, ratio = 0., 1.
        for n, (i, _, dm, r) in zip(counts, species, strict=True):
            required[i] += n
            shift += n * dm
            ratio *= r**n / factorial(n)
        rows.append((order, shift, ratio, required))
    rows.sort()
    return list(zip(*rows, strict=True))[1:]


class IsotopeEnvelope(nn.Module):
    def __init__(self):
        super().__init__()
        shift, factor, required = _patterns()
        self.register_buffer("shift", torch.tensor(shift, dtype=torch.float32), persistent=False)
        self.register_buffer("factor", torch.tensor(factor, dtype=torch.float32), persistent=False)
        self.register_buffer("required", torch.tensor(required), persistent=False)
        self.register_buffer("steps", torch.arange(4), persistent=False)
        self.register_buffer("columns", torch.tensor([ELEMENT_INDEX[e] for e in SYMBOLS]), persistent=False)
        self.register_buffer("light_log", torch.tensor([ISOTOPES[e][0][1] for e in SYMBOLS]).log(),
                             persistent=False)

    def forward(self, ion_counts: torch.Tensor) -> torch.Tensor:
        counts = ion_counts.detach()[..., self.columns].float()
        # Falling factorial per element. Unused terms contribute one.
        n = (counts[..., :, None] - self.steps).clamp_min(0.)
        n0, n1, n2, n3 = n.unbind(-1)
        falling = torch.stack((torch.ones_like(n0), n0, n0 * n1, n0 * n1 * n2, n0 * n1 * n2 * n3), dim=-1)
        c, s, cl, br = falling.unbind(-2)
        ic, is_, icl, ibr = self.required.unbind(-1)
        p_light = (counts * self.light_log).sum(-1).exp()
        return p_light[..., None] * self.factor * c[..., ic] * s[..., is_] * cl[..., icl] * br[..., ibr]
