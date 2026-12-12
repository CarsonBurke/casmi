from __future__ import annotations

import numpy as np
import torch

from casmi.core.chem import ELEMENTS, MONOISOTOPIC

NUCLIDES: dict[str, tuple[tuple[float, float], ...]] = {
    "C": ((12.0, 0.9893), (13.00335483507, 0.0107)),
    "H": ((1.00782503223, 0.999885), (2.01410177812, 0.000115)),
    "N": ((14.00307400443, 0.99636), (15.00010889888, 0.00364)),
    "O": ((15.99491461957, 0.99757), (16.99913175650, 0.00038), (17.99915961286, 0.00205)),
    "S": ((31.9720711744, 0.9499), (32.9714589098, 0.0075), (33.967867004, 0.0425)),
    "Cl": ((34.968852682, 0.7576), (36.965902602, 0.2424)),
    "Br": ((78.9183376, 0.5069), (80.9162897, 0.4931)),
    "Si": ((27.97692653465, 0.92223), (28.9764946649, 0.04685), (29.973770136, 0.03092)),
    "Se": ((79.9165218, 0.4961), (81.9166995, 0.0873)),
    "K": ((38.9637064864, 0.932581), (39.963998166, 0.000117), (40.9618252579, 0.067302)),
}
QUANTITIES = ("R1", "S1", "R1SQ", "S1R1", "R2", "S2")
WEIGHT_SUMS = tuple(QUANTITIES.index(q) for q in ("R1", "R1SQ", "R2"))


def _table() -> np.ndarray:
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
C13_DELTA = NUCLIDES["C"][1][0] - 12.0


def isotope_sums(counts: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return counts.to(table.dtype) @ table


def weights(sums: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return pair_weights(*(sums[..., i] for i in WEIGHT_SUMS))


def pair_weights(r1: torch.Tensor, r1sq: torch.Tensor, r2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = 0.5 * (r1 * r1 - r1sq)
    pairs = torch.where(pairs.abs() <= 1e-12 * (r1 * r1 + r1sq), 0.0, pairs)
    return r1, r2 + pairs


def centroids(sums: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r1, s1, s1r1, s2 = sums[..., 0], sums[..., 1], sums[..., 3], sums[..., 5]
    w1, w2 = weights(sums)
    c2 = s2 + s1 * r1 - s1r1
    one = torch.where(w1 > 0, s1 / torch.where(w1 > 0, w1, 1.0), C13_DELTA)
    two = torch.where(w2 > 0, c2 / torch.where(w2 > 0, w2, 1.0), 2 * C13_DELTA)
    return one, two


def order_log_shares(ion: tuple[torch.Tensor, torch.Tensor], loss: tuple[torch.Tensor, torch.Tensor],
                     log_t1: torch.Tensor, log_t2: torch.Tensor, floor: float = 1e-30) -> torch.Tensor:
    f1, f2 = (w.clamp(min=0) for w in ion)
    l1, l2 = (w.clamp(min=0) for w in loss)
    t1, t2 = torch.exp(log_t1), torch.exp(log_t2)
    i0 = 1 + t1 * l1 + t2 * l2
    i1 = f1 * (t1 + t2 * l1)
    i2 = t2 * f2
    total = i0 + i1 + i2
    return torch.log(torch.stack([i0, i1, i2], -1).clamp(min=floor)) - torch.log(total)[..., None]


def isotopologue_reference(counts: dict[str, int], max_order: int = 2) -> np.ndarray:
    dist = {0: (1.0, 0.0)}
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
