"""Pair features and exact legal inference. No supervision, source labels or judge imports."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from casmi.chem import ELECTRON, MONOISOTOPIC
from scripts.discovery.far_proposer import (
    HYDROGEN,
    _pair_ranges,
    _record,
    _score,
    centroids,
    observations,
    ordered,
    product,
)
from scripts.discovery.far_proposer_grammar import SITE, require
from scripts.discovery.ring_assembly_search import ordered_rings

WATER = 2 * HYDROGEN + MONOISOTOPIC["O"]
N_FEATURES = 38
OUTPUTS = ("old_bridge", "old_ring", "old_joint", "fit_bridge", "fit_ring", "fit_joint")


def observed(scans, grid):
    """Decompose the original evidence and add water-loss analogues without thresholds on support."""
    channels = np.zeros((4, len(grid)))
    direct, loss, dry, hydrated = channels
    for precursor, sign, mz, y in observations(scans):
        if not len(y):
            continue
        y = y / y.max()
        for delta in (0.0, 2 * sign * HYDROGEN):
            key = mz + sign * ELECTRON - delta
            _record(grid, key, y, direct)
            _record(grid, key + WATER, y, dry)
        for delta in (-HYDROGEN, HYDROGEN):
            key = precursor - mz - delta
            _record(grid, key, y, loss)
            _record(grid, key - WATER, y, hydrated)
    return channels


@njit(cache=True)
def _chemistry(data, offsets):
    """Root environment and spare H. Only the projected part's own drawing is inspected."""
    flags = np.zeros((len(offsets), 5), np.int8)
    for i, start in enumerate(offsets):
        n = data[start]
        for j in range(start + 1, start + 1 + n):
            v = data[j]
            if v & SITE:
                flags[i, 0] = 1 if v & 16384 else 0
                flags[i, 1] = (v >> 4) & 15
            elif v & 240:
                flags[i, 2] = 1
            if v & 16384:
                flags[i, 3] = 1
        flags[i, 4] = min(n, 100)
    return flags


class Parts:
    def __init__(self, table):
        self.mass = table["mass"].to_numpy()
        self.grid, self.rep = np.unique(self.mass, return_inverse=True)
        self.atom = table["atom"].to_numpy()
        self.allowed = table["partners"].to_numpy()
        self.owner = table["owners"].explode(empty_as_null=False).to_numpy()
        count = table["owners"].list.len().to_numpy().astype(np.int64)
        self.off = np.cumsum(count) - count
        self.part = np.repeat(np.arange(len(table)), count)
        self.logcount = np.log(count)
        self.drawings = table["drawing"].to_list()
        sizes = np.fromiter((len(v) // 4 for v in self.drawings), np.int64)
        self.flags = _chemistry(np.frombuffer(b"".join(self.drawings), np.uint32), np.cumsum(sizes) - sizes)
        self.ids = np.arange(len(table))

    def project(self, keep, contacts):
        """Fit projection keeps original owner coordinates only for elementwise cosine lookups."""
        active = keep[self.owner]
        projected = object.__new__(Parts)
        projected.owner = self.owner[active]
        require(len(projected.owner), "empty fit projection")
        parent = self.part[active]
        projected.off = np.flatnonzero(np.r_[True, np.diff(parent) != 0])
        rows = projected.ids = parent[projected.off]
        projected.allowed = np.bitwise_or.reduceat(contacts[active], projected.off)
        projected.logcount = np.log(np.diff(np.r_[projected.off, len(parent)]))
        projected.grid = self.grid
        for field in ("atom", "flags", "mass", "rep"):
            setattr(projected, field, getattr(self, field)[rows])
        return projected

    def query(self, scans, cosines):
        return centroids(scans), observed(scans, self.grid), cosines

    def space(self, evidence, ring):
        centres, peaks, cosine = evidence
        analog = np.maximum.reduceat(cosine[self.owner], self.off)
        side = 0.35 * np.minimum(5.0, self.logcount) + (3 * peaks[0] + 2 * peaks[1])[self.rep]
        mass = self.mass - HYDROGEN if ring else self.mass
        params = Features(
            mass, centres, self.atom, self.allowed, self.logcount, self.rep, peaks, self.flags, analog, ring
        )
        if not len(centres):
            return Space(np.empty(0), np.empty(0, np.int64), params)
        ranges, n = _pair_ranges(mass, centres)
        scores, pairs = _score(ranges, n, mass, centres, self.atom, self.allowed, side, analog)
        if ring:
            size = _valid(scores, pairs, self.flags)
            scores, pairs = scores[:size], pairs[:size]
        return Space(scores, pairs, params)


@njit(cache=True)
def _valid(scores, pairs, flags):
    """A second link requires H on both sides and at least one site away from its root."""
    k = 0
    for idx, pair in enumerate(pairs):
        i, j = divmod(pair, len(flags))
        if (flags[i, 1] or flags[i, 2]) and (flags[j, 1] or flags[j, 2]) and (flags[i, 2] or flags[j, 2]):
            scores[k], pairs[k] = scores[idx], pair
            k += 1
    return k


class Features(NamedTuple):
    mass: np.ndarray
    centres: np.ndarray
    atom: np.ndarray
    contact: np.ndarray
    frequency: np.ndarray
    rep: np.ndarray
    peaks: np.ndarray
    flags: np.ndarray
    analog: np.ndarray
    ring: bool


class Space(NamedTuple):
    base: np.ndarray
    pairs: np.ndarray
    features: Features


@njit(cache=True, inline="always")
def _vector(out, pair, data):
    """Bounded residual coordinates. The lighter side is always first by mass."""
    i, j = divmod(pair, len(data.mass))
    total = data.mass[i] + data.mass[j]
    error = 1e20
    for centre in data.centres:
        error = min(error, abs(total - centre) / max(0.005, centre * 15e-6))
    frac = data.mass[i] / total
    ai, aj = data.atom[i], data.atom[j]
    ni, nj = data.contact[i], data.contact[j]
    fi, fj = min(6.0, data.frequency[i]), min(6.0, data.frequency[j])
    ci, cj = data.analog[i], data.analog[j]
    di, li, wi, hi = data.peaks[:, data.rep[i]]
    dj, lj, wj, hj = data.peaks[:, data.rep[j]]
    a = np.sqrt(frac) * ci
    b = np.sqrt(1 - frac) * cj
    out[0] = 1.5 * error
    out[1] = error**2
    out[2] = 2 * frac
    out[3] = int(data.flags[i, 4] <= 2)
    out[4] = 0.5 * (fi + fj)
    out[5] = 0.5 * min(fi, fj)
    out[6] = 0.5 * (fi - fj)
    out[7] = int(fi == 0.0 and fj == 0.0)
    out[8] = int(ai == 0 and aj == 0)
    out[9] = int(ai != 0 and aj != 0)
    out[10] = int(ai == 0 and aj != 0)
    out[11] = ((ni >> aj) & 1) + ((nj >> ai) & 1)
    out[12] = int(ni == 2) + int(nj == 2)
    out[13] = int((ni & 2) != 0 and (nj & 2) != 0)
    out[14] = data.flags[i, 0] + data.flags[j, 0]
    out[15] = data.flags[i, 3] * data.flags[j, 3]
    out[16] = 0.5 * (data.flags[i, 1] + data.flags[j, 1])
    out[17] = 2.0 * (a + b)
    out[18] = 2.0 * min(ci, cj)
    out[19] = 2.0 * (ci + cj)
    out[20] = 2.0 * (a - b)
    out[21] = 2.0 * (di + dj)
    out[22] = 2.0 * (li + lj)
    out[23] = 2.0 * max(di, li)
    out[24] = 2.0 * max(dj, lj)
    out[25] = wi + wj
    out[26] = hi + hj
    out[27] = max(li * dj, lj * di)
    out[28] = min(max(di, li), max(dj, lj))
    out[29] = 2.0 * (max(di, li) * ci + max(dj, lj) * cj)
    out[30] = min(di, li) + min(dj, lj)
    out[31] = 0.5 * (fi * ci + fj * cj)
    out[32] = 0.5 * (fi * max(di, li) + fj * max(dj, lj))
    out[33] = 2.0 * (a + b) * data.ring
    out[34] = (di + dj + li + lj) * data.ring
    out[35] = frac * 2 * data.ring
    out[36] = 0.5 * (fi + fj) * data.ring
    out[37] = (int(ni == 2) + int(nj == 2)) * data.ring


@njit(cache=True)
def matrix(pairs, data):
    out = np.empty((len(pairs), N_FEATURES))
    for i, pair in enumerate(pairs):
        _vector(out[i], pair, data)
    return out


@njit(cache=True)
def rescore(space, weights):
    """Stream scores over all legal pairs, with one scratch feature row."""
    row = np.empty(N_FEATURES)
    scores = space.base.copy()
    for i, pair in enumerate(space.pairs):
        _vector(row, pair, space.features)
        for k in range(N_FEATURES):
            scores[i] += row[k] * weights[k]
    return scores


def joint(bridge, ring):
    out = []
    for i in range(5):
        out.extend(bridge[4 * i : 4 * i + 4])
        out.extend(ring[i : i + 1])
    return out


def predict(bank, evidence, weights):
    draws = bank.drawings
    rows = {}
    for route in (False, True):
        space = bank.space(evidence, route)
        for model, scores in (("old", space.base), ("fit", rescore(space, weights))):
            if route:
                rows[model + "_ring"] = ordered_rings(scores, space.pairs, draws)[0]
            else:
                order = ordered(scores, space.pairs, draws)
                rows[model + "_bridge"] = [product(draws[i], draws[j]) for i, j in order]
    for model in ("old", "fit"):
        rows[model + "_joint"] = joint(rows[model + "_bridge"], rows[model + "_ring"])
    return rows
