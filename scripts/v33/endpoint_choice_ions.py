"""Counterfactual ion coordinates for one measured scan and one proposed attachment."""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.forward.data import (
    ELECTRON,
    I_C,
    I_H,
    I_N,
    I_O,
    ITEMS_V8,
    ITEMS_V10,
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    M_H,
    M_H2O,
    MATCH_ABS,
    MATCH_PPM,
)
from scripts.discovery.frontier_ions import stored_graph

BASE = ("peak", "fit", "paths", "plain", "unshifted", "even", "water", "other", "carrier")
LOCAL = (
    "site",
    "retained",
    "lost",
    "adjacent",
    "remote",
    "hetero",
    "ring",
    "plain",
    "parity",
    "water",
    "other",
    "terminal",
    "core_terminal",
    "side_terminal",
)
SHIFT = (
    "r_valid",
    "r_only",
    "r_both",
    "r_strength",
    "r_parity",
    "r_plain",
    "l_valid",
    "l_only",
    "l_both",
    "l_strength",
    "l_parity",
    "l_plain",
)
L, S, W = len(BASE), len(BASE) + len(LOCAL), len(BASE) + len(LOCAL) + len(SHIFT)


@njit(cache=True, inline="always")
def _in(lo, hi, i):
    mask = lo if i < 64 else hi
    return int((mask >> np.uint64(i % 64)) & np.uint64(1))


@njit(cache=True, nogil=True)
def _paths(atoms, bonds, types, cuts, edges, lo, hi, site):
    """An eligible path separates sites, cuts outside the moving part and includes all or none of it."""
    data = np.zeros((len(cuts), 5), np.int64)
    for f, k in enumerate(cuts):
        old = _in(lo[f], hi[f], site.anchor)
        dest = _in(lo[f], hi[f], site.alternate)
        mobile = _in(lo[f], hi[f], site.fixed)
        inside = False
        for i in range(k):
            e = edges[f, i]
            a, b = bonds[e]
            inside |= site.residue[a] and site.residue[b]
            data[f, 1] |= int(atoms[a, 0] != I_C or atoms[b, 0] != I_C)
            data[f, 2] |= int(types[e, 2])
            data[f, 3] |= int(a == site.anchor or b == site.anchor)
            data[f, 4] |= int(a == site.alternate or b == site.alternate)
        if mobile != old:
            data[f, 0] = 2 + mobile
        elif not inside and old != dest:
            data[f, 0] = 1 if old else -1
    return data


@njit(cache=True, inline="always")
def _feasible(fm, h, lane, move, counts):
    return (
        fm[I_C] - move * counts[I_C] >= LANE64_DC[lane]
        and fm[I_N] - move * counts[I_N] >= LANE64_DN[lane]
        and fm[I_O] - move * counts[I_O] >= LANE64_DO[lane]
        and fm[I_H] - move * counts[I_H] + h >= LANE64_DH_LOSS[lane]
    )


@njit(cache=True, inline="always")
def _tol(m):
    return max(MATCH_ABS, m * MATCH_PPM * 1e-6)


@njit(cache=True)
def _companion(mz, weight, expected):
    tol = _tol(expected) * 1.001
    p = np.searchsorted(mz, expected - tol)
    best = -1
    while p < len(mz) and mz[p] <= expected + tol:
        if abs(mz[p] - expected) <= _tol(mz[p]) and (best < 0 or weight[p] > weight[best]):
            best = p
        p += 1
    return best


@njit(cache=True, nogil=True)
def _join(mz, weight, precursor, charge, carrier, carrier_h, graph, shift_mass, change, companions):
    """Link matched peaks to a second location in the same scan. No peer spectrum."""
    mass, fm, order, first, following, cuts, labels = graph
    out = np.zeros((len(mz), 3, W), np.float64)
    sign = 1 if charge > 0 else -1
    for lane in range(ITEMS_V10):
        primary = lane < ITEMS_V8
        carrier_used = LANE64_CARRIER[lane]
        if carrier_used and not np.isfinite(carrier):
            continue
        h = carrier_h if carrier_used else sign
        delta = (carrier if carrier_used else sign * M_H) - charge * ELECTRON
        dh = lane // 6 - 3
        loss = LANE64_DO[lane]
        delta += dh * M_H - loss * M_H2O if primary else LANE64_NL_MASS_DELTA[lane]
        plain = primary and loss == 0
        p = 0
        for u in order:
            m = mass[u] + delta
            while p < len(mz) and mz[p] + _tol(mz[p]) < m:
                p += 1
            if p == len(mz):
                break
            if m < mz[p] - _tol(mz[p]) or m <= 1 or not _feasible(fm[u], h, lane, 0, change):
                continue
            j = p
            while j < len(mz) and mz[j] - _tol(mz[j]) <= m:
                quality = max(0.0, 1.0 - abs(mz[j] - m) / _tol(mz[j]))
                f = first[u]
                while f >= 0:
                    n = int(cuts[f])
                    row = out[j, max(n - 1, 0)]
                    parity = primary and (n - dh) % 2 == 0
                    row[0] = 1.0
                    row[1] = max(row[1], quality)
                    row[2] += 1
                    row[3] += plain
                    row[4] += primary and dh == 0
                    row[5] += parity
                    row[6] += primary and loss > 0
                    row[7] += not primary
                    row[8] += carrier_used
                    action = labels[f, 0]
                    if action >= 2:
                        row[L + 11] += 1
                        row[L + 12] += action == 2
                        row[L + 13] += action == 3
                    if action == 1 or action == -1:
                        row[L] += 1
                        row[L + 1] += action == 1
                        row[L + 2] += action == -1
                        row[L + 3] += labels[f, 3]
                        row[L + 4] += labels[f, 4]
                        row[L + 5] += labels[f, 1]
                        row[L + 6] += labels[f, 2]
                        row[L + 7] += plain
                        row[L + 8] += parity
                        row[L + 9] += primary and loss > 0
                        row[L + 10] += not primary
                        partner = m - action * shift_mass
                        if (
                            partner > 1
                            and partner < precursor - 1.5
                            and _feasible(fm[u], h, lane, action, change)
                        ):
                            other = _companion(mz, weight, partner)
                            w = weight[other] if other >= 0 else 0.0
                            if w > 0 and other != j:
                                companions[min(j, other), max(j, other)] = True
                            q = S if action == 1 else S + 6
                            row[q] += 1
                            row[q + 1] += w == 0
                            row[q + 2] += w > 0
                            row[q + 3] += weight[j] / (w + weight[j])
                            row[q + 4] += parity and w == 0
                            row[q + 5] += plain and w == 0
                    f = following[f]
                j += 1
    for j in range(len(mz)):
        for d in range(3):
            for z in range(2, W):
                out[j, d, z] = np.log1p(out[j, d, z])
    return out


@njit(cache=True)
def _index(fids, mass, ncut, maxcut):
    first = np.full(len(mass), -1, np.int32)
    following = np.empty(len(fids), np.int32)
    for f, u in enumerate(fids):
        if ncut[f] <= maxcut:
            following[f], first[u] = first[u], f
    return np.argsort(mass), first, following


def pack(col, row, site, maxcut):
    atoms, bonds, types = stored_graph(col, row)
    f = slice(*col["frag_off"][row : row + 2])
    u = slice(*col["formula_off"][row : row + 2])
    cuts = col["frag_cuts"][f]
    mass = col["formula_mass"][u]
    labels = _paths(
        atoms, bonds, types, cuts, col["frag_cut_bonds"][f], col["frag_lo"][f], col["frag_hi"][f], site
    )
    return (mass, col["formulas"][u], *_index(col["frag_formula"][f], mass, cuts, maxcut), cuts, labels)


def local_context(graph, site):
    """Attachment context interacts only with measured response, with no bare site intercept."""
    atoms, bonds, types = graph
    a = site.anchor
    mask = (bonds[:, 0] == a) | (bonds[:, 1] == a)
    mask[site.edge] = False
    other = np.sum(bonds[mask], 1) - a
    adj = atoms[other]
    return np.array(
        [
            atoms[a, 0] == I_C,
            atoms[a, 0] == I_O,
            atoms[a, 0] == I_N,
            atoms[a, 4],
            atoms[a, 5] > 0,
            atoms[a, 2] == 0,
            atoms[a, 1] >= 3,
            (adj[:, 0] != I_C).any(),
            (adj[:, 4] > 0).any(),
            (types[mask, 0] == 2).any(),
            ((atoms[:, 0] == I_O) & (site.distance[0] == 2) & ~site.residue).any(),
            ((atoms[:, 0] == I_N) & (site.distance[0] <= 2) & ~site.residue).any(),
        ],
        dtype=float,
    )


def response(per_peak, weight):
    # First channel deliberately excludes within-peak intensity comparisons in model selection.
    return np.stack((per_peak.mean(0), np.tensordot(weight, per_peak, axes=1)))
