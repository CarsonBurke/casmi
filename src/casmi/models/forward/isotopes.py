"""Exact isotope satellites of item ions: abundances and centroid masses of the +1 and +2 isotopologue orders.

An ion of composition n (atoms per element) has isotopologue orders 0 (monoisotopic), 1 and 2 above it. Every atom
is independently heavy with its natural ratios r (isotope abundance over the monoisotope's), so relative to the
monoisotopologue

    W1 = sum_e n_e r1_e                                   (one +1 atom)
    W2 = sum_e n_e r2_e + (W1^2 - sum_e n_e r1_e^2) / 2   (one +2 atom, or two distinct +1 atoms)

where r1_e sums the element's +1 isotopes and r2_e its +2 ones. Every quantity is linear in the counts but for the
pair term, which is a function of linear sums, so a composition's six sums (`QUANTITIES`) give everything:
`ISOTOPES @ counts`. The order's centroid offset (abundance-weighted mass above the monoisotope) is S1 / W1 and
(S2 + S1 R1 - S1R1) / W2, from the same sums.

Fragment ions in an MS2 spectrum carry heavy atoms only as far as the precursor's isolation transmitted the
precursor's heavy isotopologues. With t_k the transmission of precursor order k relative to order 0, a fragment f
of precursor P = f + L (L the neutral loss) has order n with weight sum_m t_{n+m} Pf(n) PL(m), the fragment's and
the loss's isotopes being independent. Up to order 2 (relative to Pf(0) PL(0)):

    I0 = 1 + t1 WL1 + t2 WL2,   I1 = Wf1 (t1 + t2 WL1),   I2 = t2 Wf2

normalised over the three orders (`order_log_shares`). With t = 1 (an isolation window wide enough for the
precursor's isotopes) these approach the fragment's natural abundances (exactly so up to the terms of orders above
2 that the truncation drops). Orders beyond 2 (Br2, Cl3, large carbon counts)
are left out; boron's and selenium's lighter-than-monoisotopic isotopes are not modelled (their isotopologues sit
below the monoisotope).
"""

from __future__ import annotations

import numpy as np
import torch

from casmi.chem import ELEMENTS, MONOISOTOPIC

# (isotope mass, abundance) per element: the monoisotope first (CIAAW representative abundances, AME masses).
NUCLIDES: dict[str, tuple[tuple[float, float], ...]] = {
    "C": ((12.0, 0.9893), (13.00335483507, 0.0107)),
    "H": ((1.00782503223, 0.999885), (2.01410177812, 0.000115)),
    "N": ((14.00307400443, 0.99636), (15.00010889888, 0.00364)),
    "O": ((15.99491461957, 0.99757), (16.99913175650, 0.00038), (17.99915961286, 0.00205)),
    "S": ((31.9720711744, 0.9499), (32.9714589098, 0.0075), (33.967867004, 0.0425)),
    "Cl": ((34.968852682, 0.7576), (36.965902602, 0.2424)),
    "Br": ((78.9183376, 0.5069), (80.9162897, 0.4931)),
    "Si": ((27.97692653465, 0.92223), (28.9764946649, 0.04685), (29.973770136, 0.03092)),
    "Se": ((79.9165218, 0.4961), (81.9166995, 0.0873)),  # the +2 isotope only (74-78Se lie below)
    "K": ((38.9637064864, 0.932581), (39.963998166, 0.000117), (40.9618252579, 0.067302)),
}
QUANTITIES = ("R1", "S1", "R1SQ", "S1R1", "R2", "S2")
WEIGHT_SUMS = tuple(QUANTITIES.index(q) for q in ("R1", "R1SQ", "R2"))  # the sums the weights read (`weights`)


def _table() -> np.ndarray:
    """(elements, QUANTITIES) float64: per atom r1, r1 * delta1, r1^2, (r1 * delta1) * r1, r2, r2 * delta2."""
    out = np.zeros((len(ELEMENTS), len(QUANTITIES)))
    for i, e in enumerate(ELEMENTS):
        nuc = NUCLIDES.get(e, ())
        if not nuc:
            continue
        (m0, a0), rest = nuc[0], nuc[1:]
        assert abs(m0 - MONOISOTOPIC[e]) < 1e-9, e
        r1 = s1 = r2 = s2 = 0.0
        for m, a in rest:
            order = round(m - m0)
            r, s = a / a0, a / a0 * (m - m0)
            if order == 1:
                r1, s1 = r1 + r, s1 + s
            elif order == 2:
                r2, s2 = r2 + r, s2 + s
            else:
                raise AssertionError(f"{e}: an isotope of order {order}")
        out[i] = (r1, s1, r1 * r1, s1 * r1, r2, s2)
    return out


ISOTOPES = _table()
C13_DELTA = NUCLIDES["C"][1][0] - 12.0  # the centroid of an order without heavy atoms (any value: its weight is 0)


def isotope_sums(counts: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """(..., elements) atom counts -> (..., QUANTITIES) sums, in `table`'s dtype (float64 for masses)."""
    return counts.to(table.dtype) @ table


def weights(sums: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W1, W2 (relative to the monoisotopologue) of compositions with these sums."""
    return pair_weights(*(sums[..., i] for i in WEIGHT_SUMS))


def pair_weights(r1: torch.Tensor, r1sq: torch.Tensor, r2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`weights` from the three sums it reads (`WEIGHT_SUMS`), each its own tensor."""
    # The pairs of distinct +1 atoms, (r1^2 - r1sq) / 2, cancel exactly where at most one atom can go +1 (C1, a lone
    # S): rounding (a compiler's fused multiply-add included) leaves a residue of either sign at the ulp scale of r1^2,
    # which must read as the zero it is, or an order of weight ~1e-17 gets a 0 / 0 centroid that differs between
    # paths (a compiled step's +2 sub-row of [C+Na]+ landed on its monoisotope). Real pair terms are >= ~1e-6 of r1^2.
    pairs = 0.5 * (r1 * r1 - r1sq)
    pairs = torch.where(pairs.abs() <= 1e-12 * (r1 * r1 + r1sq), 0.0, pairs)
    return r1, r2 + pairs


def centroids(sums: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orders 1 and 2's abundance-weighted mass above the monoisotope (C13_DELTA, 2 C13_DELTA for an order of
    weight 0)."""
    r1, s1, s1r1, s2 = sums[..., 0], sums[..., 1], sums[..., 3], sums[..., 5]
    w1, w2 = weights(sums)
    c2 = s2 + s1 * r1 - s1r1
    one = torch.where(w1 > 0, s1 / torch.where(w1 > 0, w1, 1.0), C13_DELTA)
    two = torch.where(w2 > 0, c2 / torch.where(w2 > 0, w2, 1.0), 2 * C13_DELTA)
    return one, two


def order_log_shares(ion: tuple[torch.Tensor, torch.Tensor], loss: tuple[torch.Tensor, torch.Tensor],
                     log_t1: torch.Tensor, log_t2: torch.Tensor, floor: float = 1e-30) -> torch.Tensor:
    """(..., 3) log share of orders 0, 1, 2 of fragment ions of weights `ion` (W1, W2: `weights`), neutral losses of
    weights `loss` (of the sums their precursor's minus the ion's; clamped at 0 where a column's ion holds atoms its
    precursor lacks) and precursor transmissions exp(log_t1), exp(log_t2) relative to order 0 (broadcast against the
    leading dims)."""
    f1, f2 = (w.clamp(min=0) for w in ion)
    l1, l2 = (w.clamp(min=0) for w in loss)
    t1, t2 = torch.exp(log_t1), torch.exp(log_t2)
    i0 = 1 + t1 * l1 + t2 * l2
    i1 = f1 * (t1 + t2 * l1)
    i2 = t2 * f2
    total = i0 + i1 + i2
    return torch.log(torch.stack([i0, i1, i2], -1).clamp(min=floor)) - torch.log(total)[..., None]


def isotopologue_reference(counts: dict[str, int], max_order: int = 2) -> np.ndarray:
    """Brute force for tests: the relative weights W0..W_max_order of a composition by convolving every atom's
    isotope distribution (exact, float64), and each order's centroid offset: (orders, 2) of (weight / W0, offset)."""
    dist = {0: (1.0, 0.0)}  # order -> (weight, weighted mass offset)
    for e, n in counts.items():
        nuc = NUCLIDES.get(e, ())
        if not nuc:
            continue
        (m0, a0), rest = nuc[0], nuc[1:]
        atom = {0: (1.0, 0.0)} | {round(m - m0): (a / a0, a / a0 * (m - m0)) for m, a in rest}
        for _ in range(n):
            new: dict[int, tuple[float, float]] = {}
            for o, (w, s) in dist.items():
                for ao, (aw, a_s) in atom.items():
                    k = o + ao
                    if k > max_order:
                        continue
                    pw, ps = new.get(k, (0.0, 0.0))
                    new[k] = (pw + w * aw, ps + s * aw + w * a_s)
            dist = new
    out = np.zeros((max_order + 1, 2))
    for o in range(max_order + 1):
        w, s = dist.get(o, (0.0, 0.0))
        out[o] = (w, s / w if w > 0 else np.nan)
    return out
