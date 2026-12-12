"""Query-independent residual ion support and its mixture with bond-cut emission."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from numba import njit
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELECTRON, adduct_carrier, parse_adduct
from casmi.forward.data import H_SHIFTS, I_H, I_O, M_H, M_H2O, N_LOSS


@dataclass(frozen=True)
class Palette:
    """Neutral product and loss counts, in the repository's element order."""

    products: np.ndarray
    losses: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Palette:
        with np.load(path, allow_pickle=False) as rows:
            products, losses = (rows[n].astype(np.int16) for n in ("ions", "losses"))
        if any(a.ndim != 2 or a.shape[1] != len(ELEMENT_MASSES) or not len(a) or
               (a < 0).any() or not a.any(axis=1).all() or len(np.unique(a, axis=0)) != len(a)
               for a in (products, losses)):
            raise ValueError("invalid residual formula palette")
        return cls(products, losses)

    @property
    def terms(self) -> int:
        return 2 * len(self.products) + len(self.losses)


def ion_counts(parts) -> np.ndarray:
    counts = np.zeros(len(ELEMENT_MASSES), np.int16)
    for element, n in parts:
        counts[ELEMENT_INDEX[element]] += n
    return counts


@lru_cache(maxsize=64)
def _acquisition(adduct_name: str) -> tuple[int, np.ndarray, np.ndarray] | None:
    adduct = parse_adduct(adduct_name)
    if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
        return None
    proton = ion_counts((("H", adduct.charge),))
    _, carrier = adduct_carrier(adduct_name)
    carriers = np.stack((proton, ion_counts(carrier.items()))) if carrier is not None else proton[None, :]
    return adduct.charge, ion_counts(adduct.delta), carriers


@njit(cache=True)
def _already_cut(ion, mass, cuts, cut_masses, carriers):
    """Exact charged composition match after a necessary narrow mass lookup."""
    for carrier in carriers:
        delta = 0.0
        for i in range(len(ion)):
            delta += carrier[i] * ELEMENT_MASSES[i]
        for water in range(N_LOSS):
            for shift in H_SHIFTS:
                base = mass - delta - shift * M_H + water * M_H2O
                lo = np.searchsorted(cut_masses, base - 1e-7)
                hi = np.searchsorted(cut_masses, base + 1e-7, side="right")
                for row in range(lo, hi):
                    if cuts[row, I_O] < water:
                        continue
                    exact = True
                    for e in range(len(ion)):
                        x = cuts[row, e] + carrier[e]
                        if e == I_H:
                            x += shift - 2 * water
                        elif e == I_O:
                            x -= water
                        if x != ion[e]:
                            exact = False
                            break
                    if exact:
                        return True
    return False


def support(palette: Palette, precursor: np.ndarray, cuts: np.ndarray, cut_masses: np.ndarray,
            adduct_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return palette term IDs and exact monoisotopic m/z, sorted by ascending m/z.

    A loss is subtracted from the theoretical precursor ion. A product may retain the
    adduct carrier or take the polarity's proton form. Every charged composition has
    one slot, and any composition reachable in the cut items is assigned to that basis.
    """
    acquisition = _acquisition(adduct_name)
    if acquisition is None:
        return np.empty(0, np.int32), np.empty(0, np.float64)
    charge, delta, carriers = acquisition
    precursor = np.asarray(precursor, np.int16)
    precursor_ion = precursor + delta
    if (precursor_ion < 0).any():
        return np.empty(0, np.int32), np.empty(0, np.float64)
    n = len(palette.products)
    idx = np.flatnonzero((palette.products <= precursor).all(axis=1))
    products = palette.products[idx]
    ids = [idx + n * k for k in range(len(carriers))]
    ions = [products + delta for delta in carriers]
    ids.append(2 * n + np.arange(len(palette.losses)))
    ions.append(precursor_ion - palette.losses)
    ids, ions = np.concatenate(ids), np.concatenate(ions)
    masses = ions @ ELEMENT_MASSES
    pmz = precursor_ion @ ELEMENT_MASSES - charge * ELECTRON
    mz = masses - charge * ELECTRON
    valid = (ions >= 0).all(axis=1) & (mz > 1) & (mz <= pmz + 1e-7)
    ids, ions, mz, masses = ids[valid], ions[valid], mz[valid], masses[valid]
    distinct = np.sort(np.unique(ions, axis=0, return_index=True)[1])
    order = np.argsort(cut_masses, kind="stable")
    cut_masses, cuts = cut_masses[order], cuts[order]
    keep = _exclude_cuts(ions, masses, distinct, cuts, cut_masses, carriers)
    order = keep[np.lexsort((ids[keep], mz[keep]))]
    return ids[order].astype(np.int32), mz[order]


@njit(cache=True, nogil=True)
def _exclude_cuts(ions, masses, distinct, cuts, cut_masses, carriers):
    keep = np.empty(len(distinct), np.int64)
    n = 0
    for i in distinct:
        if not _already_cut(ions[i], masses[i], cuts, cut_masses, carriers):
            keep[n] = i
            n += 1
    return keep[:n]


class RearrangementHead(nn.Module):
    """Candidate graph and acquisition jointly control residual intensities and their mixture share."""

    def __init__(self, state_dim: int, terms: int, hidden: int = 128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * state_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.terms = nn.Linear(hidden, terms)
        self.share = nn.Linear(hidden, 1)
        nn.init.zeros_(self.share.weight)
        nn.init.constant_(self.share.bias, -3.5)

    def forward(self, molecule: torch.Tensor, acquisition: torch.Tensor,
                terms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.proj(torch.cat((molecule, acquisition), dim=-1))
        return self.terms(hidden).gather(-1, terms).float(), self.share(hidden).squeeze(-1).float()


def mix(cut_logp: torch.Tensor, cut_spec: torch.Tensor, residual_logits: torch.Tensor, allowed: torch.Tensor,
        share_logit: torch.Tensor, cut_valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Mass-normalised cut and residual weights, for the Gaussian scorer and simulator alike.

    `cut_logp` has one row of items per cut formula and is already normalised across each spectrum.
    `allowed` masks padded residual slots. With empty support the cut law is an exact identity.
    """
    has = allowed.any(dim=-1)
    logits = residual_logits.masked_fill(~allowed, -torch.inf)
    safe = torch.where(has[:, None], logits, 0.0)
    residual_mass = F.logsigmoid(share_logit)
    if cut_valid is not None:
        residual_mass = torch.where(cut_valid, residual_mass, 0.0)
    residual = (F.log_softmax(safe, dim=-1) + residual_mass[:, None]).masked_fill(~allowed, -torch.inf)
    cut_mass = torch.where(has, F.logsigmoid(-share_logit), 0.0)
    return cut_logp + cut_mass[cut_spec, None], residual
