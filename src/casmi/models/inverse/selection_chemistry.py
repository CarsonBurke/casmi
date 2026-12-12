"""Transfer public chemical selection across an equal-mass pair.

No acquisition, registration, query, key, prior or address is a feature.
Composition stays exact when graph packing contracts a large molecule.
"""

from __future__ import annotations

import numpy as np
import torch
from numba import njit
from torch import nn

CLASSES = 15
PAIRS = CLASSES * (CLASSES + 1) // 2
TOPOLOGY = CLASSES + 3 * PAIRS + 9
FORMULA = 16
WIDTH = FORMULA + TOPOLOGY
ARMS = ("full", "formula", "within", "occupied", "replace")


@njit(inline="always", cache=True)
def _kind(sites, i):
    atom = sites[i]
    z = atom[0]
    hydrogen = atom[1] & 7
    aromatic = atom[2] & 8
    if z == 1:  # C
        if aromatic:
            return 0
        for k in range(4, 8):
            tag = atom[k]
            if not tag:
                break
            if tag >> 6 == 1 and sites[(tag & 63) - 1, 0] == 4:
                return 1
        if (atom[2] & 7) + hydrogen < 4:
            return 2
        return 3 + min(2, hydrogen)
    if z == 3:  # N
        if aromatic:
            return 6
        for k in range(4, 8):
            tag = atom[k]
            if not tag:
                break
            if tag >> 6:
                return 7
        return 8
    if z == 4:  # O
        if hydrogen:
            return 9
        if atom[2] & 7 == 1:
            return 10
        return 11
    if z == 5:
        return 12
    if z == 6:
        return 13
    return 14


@njit(cache=True, nogil=True)
def _counts(graphs, out):
    kinds = np.empty(48, np.int32)
    queue = np.empty(48, np.int32)
    visited = np.zeros(48, np.int64)
    for r in range(len(graphs)):
        sites = graphs[r]
        m = out[r]
        n = 0
        while n < 48 and sites[n, 0]:
            n += 1
        if not n or np.any(sites[n:]):
            raise ValueError("non-contiguous sites")
        for j in range(n):
            atom = sites[j]
            if atom[0] > FORMULA:
                raise ValueError("bad element")
            gap = False
            for k in range(4, 8):
                tag = atom[k]
                if not tag:
                    gap = True
                elif gap or not 1 <= tag & 63 <= n or tag & 63 == j + 1:
                    raise ValueError("broken neighborhood")
            c = _kind(sites, j)
            kinds[j] = c
            m[c] += 1
            m[-1] += int(atom[1] >> 3 != 8)
            m[-2] += int(atom[2] & 64 > 0)
            m[-3] += int(atom[2] & 128 > 0)
            m[-4] += int(atom[2] & 48 > 16)
            ring = atom[3] & 15
            if ring:
                m[-5 - min(4, max(0, ring - 3))] += 1
        for i in range(n):
            tick = r * 48 + i + 1
            queue[0] = i
            visited[i] = tick
            lo, hi = 0, 1
            for d in range(3):
                end = hi
                for p in range(lo, end):
                    j = queue[p]
                    for k in range(4, 8):
                        tag = sites[j, k]
                        if not tag:
                            break
                        v = (tag & 63) - 1
                        if visited[v] == tick:
                            continue
                        visited[v] = tick
                        queue[hi] = v
                        hi += 1
                        if v > i:
                            a = min(kinds[i], kinds[v])
                            b = max(kinds[i], kinds[v])
                            m[CLASSES + d * PAIRS + b * (b + 1) // 2 + a] += 1
                lo = end
                if lo == hi:
                    break


def counts(formula, sites):
    """One exact histogram per graph. Count undirected pairs at shortest distances."""
    if not (
        formula.shape == (len(sites), FORMULA)
        and formula.dtype.kind in "iu"
        and (formula >= 0).all()
        and (formula <= np.iinfo(np.uint16).max).all()
        and (formula.sum(1) > formula[:, 1]).all()
        and sites.shape == (len(formula), 48, 8)
        and sites.flags.c_contiguous
        and sites.dtype == np.uint8
    ):
        raise ValueError("invalid drawing")
    out = np.zeros((len(formula), WIDTH), dtype=np.uint16)
    out[:, :FORMULA] = formula
    _counts(sites, out[:, FORMULA:])
    return out


def holdout(nominal):
    """Split all structures at one neutral nominal mass together."""
    if nominal.ndim != 1 or nominal.dtype.kind not in "iu" or (nominal <= 0).any():
        raise ValueError("expected positive integral masses")
    return (nominal.astype(np.uint32) * np.uint32(2654435761)) >> 29 == 0


def inputs(x):
    """Formula counts, proportions and presence followed by topology counts."""
    s = x.float()
    q = s[:, :FORMULA]
    features = (q.log1p(), 4 * q / q.sum(1, keepdim=True), (q > 0).float(), s[:, FORMULA:].log1p())
    return torch.cat(features, dim=1)


class Contrast(nn.Module):
    """Two conditional log density ratios on a shared scale."""

    def __init__(self):
        super().__init__()

        def mapping(width):
            return nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 1))

        self.formula = mapping(3 * FORMULA)
        self.refine = mapping(3 * FORMULA + TOPOLOGY)

    def forward(self, features):
        f = self.formula(features[:, : 3 * FORMULA])
        # Isolate the formula fit from gradients of the graph correction.
        g = f.detach() + self.refine(features)
        return torch.cat((f, g), 1)


def shift(logits, pi):
    """Equal mixture relative to public prevalence on the same chemistry."""
    if not (0 < pi < 1 and np.isfinite(logits).all()):
        raise ValueError("invalid population odds")
    z = logits.astype(np.float64)
    return np.logaddexp(0, z) - np.log(2) - np.logaddexp(np.log1p(-pi), np.log(pi) + z)


def within(scores, group, offset, eligible):
    """Conserve all formula odds, including when a withdrawn denominator is fixed."""
    # Sort just the occupied pairs. No [owners, catalogued formulas] table.
    row, slot = np.nonzero(eligible)
    g = group[row, slot]
    _, inv = np.unique(row.astype(np.int64) * (int(g.max()) + 1) + g, return_inverse=True)
    inv = inv.ravel()
    x = scores[row, slot]

    def lse(z):
        upper = np.full(inv.max() + 1, -np.inf)
        np.maximum.at(upper, inv, z)
        mass = np.bincount(inv, np.exp(z - upper[inv]))
        return upper + np.log(mass)

    d = offset[row, slot]
    result = scores.copy()
    result[row, slot] = x + (d - (lse(x + d) - lse(x))[inv])
    return result


def apply(scores, group, allowed, logits, pi, tilt, public):
    """An unregistered structure gets no membership term or lookup."""
    target = scores.shape
    live = np.isfinite(scores)
    if not (
        scores.ndim == 2
        and group.shape == tilt.shape == public.shape == allowed.shape == target
        and scores.dtype == np.float64
        and group.dtype.kind == "i"
        and (group[live] >= 0).all()
        and np.isneginf(scores[~live]).all()
        and np.array_equal(live, np.isfinite(tilt))
        and allowed.dtype == bool
        and allowed.any()
        and live[allowed].all()
        and logits.shape == (*target, 2)
        and np.isfinite(public).all()
        and not public[~allowed].any()
        and not logits[~allowed].any()
    ):
        raise ValueError("invalid chemical projection")
    delta = np.zeros_like(logits, dtype=np.float64)
    delta[allowed] = shift(logits[allowed], pi)
    iso = within(scores, group, delta[..., 1], allowed)
    occupied = iso.copy()
    occupied[allowed] += tilt[allowed] - scores[allowed]
    full = scores + delta[..., 1]
    return dict(
        full=full, formula=scores + delta[..., 0], within=iso, occupied=occupied, replace=full - public
    )
