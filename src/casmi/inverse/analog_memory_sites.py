"""Place an edit in a measured donor without access to the completed graph.

A direct pair suggests preserving the donor product. A shifted pair suggests
preserving the donor complement. Multiple possible origins share that pair's
weight, including symmetry-related sites. No drawing's origin count or
position in a search menu appears in the evidence.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.inverse.analog_memory import KEEP, PEAKS, ref
from casmi.inverse.analog_memory_local import Graphs, _agreement, _pairs

ATOMS = 128
H = ELEMENT_INDEX["H"]


class Locations(NamedTuple):
    site: np.ndarray
    support: np.ndarray
    ambiguous: np.ndarray
    peaks: np.ndarray


class Edges(NamedTuple):
    owner: np.ndarray
    column: np.ndarray
    group: np.ndarray
    branch: np.ndarray
    delta: np.ndarray


@njit(cache=True, inline="always")
def ambiguous(left, right, loss):
    k = 1 - loss
    mass = left[k]
    return abs(float(mass) - right[k]) <= max(ref.TOL_DA, mass * ref.TOL_PPM * 1e-6)


@njit(cache=True)
def allocation(na, first, masks, origins, loss, mass, amount, out, active, weights):
    """Allocate one oriented pair to chemically distinct possible cut sides.

    An alternate hydrogen or adduct interpretation of the exact same cut
    side is one atom-level origin. Retain its best reliability. Bound all
    sites by the pair's best reliable contribution before summation.
    """
    size = 0
    best = 0.0
    for h in origins:
        token = np.int32(h[1]) * 2 + (np.int32(h[2]) ^ loss)
        w = _agreement(h, loss, mass)
        if not weights[token]:
            active[size] = token
            size += 1
        weights[token] = max(w, weights[token])
        best = max(best, w)
    if not size:
        return 0.0
    norm = 0.0
    for i in range(size):
        norm += weights[active[i]]
    total = amount * best
    for i in range(size):
        key = active[i]
        share = total * weights[key] / norm
        weights[key] = 0
        idx = first + key // 2
        reverse = bool(key % 2)
        for atom in range(na):
            member = bool(masks[idx, atom // 64] & (np.uint64(1) << np.uint64(atom % 64)))
            if member == reverse:
                out[atom] += share
    return total


@njit(cache=True)
def _one(q, library, donor, rows, aligned, site, support, ties, peaks):
    opts = np.empty((PEAKS, KEEP), np.int32)
    ends = np.zeros(PEAKS, np.int32)
    links = np.empty((PEAKS, KEEP, 4), np.int32)
    amounts = np.empty((PEAKS, KEEP), np.float64)
    active = np.empty(2 * ATOMS, np.int32)
    weights = np.zeros(2 * ATOMS, np.float64)
    _pairs(q, library, donor, rows, aligned, opts, ends, links, amounts)
    for p in range(PEAKS):
        for z in range(ends[p]):
            j = opts[p, z]
            begin, end, ip, loss = links[p, j]
            d = rows[j]
            if ambiguous(q[p], library[d, ip], loss):
                ties[j] += amounts[p, j]
                continue
            contribution = allocation(
                donor.whole[d, 5],
                donor.cut_off[d],
                donor.mask,
                donor.hits[begin:end],
                loss,
                library[d, ip, loss],
                amounts[p, j],
                site[j],
                active,
                weights,
            )
            support[j] += contribution
            peaks[j] += int(contribution > 0)


@njit(cache=True, nogil=True, parallel=True)
def _batch(query, library, donor, rows, aligned):
    n = len(query)
    site = np.zeros((n, KEEP, ATOMS), np.float32)
    support = np.zeros((n, KEEP), np.float32)
    ties = np.zeros((n, KEEP), np.float32)
    peaks = np.zeros((n, KEEP), np.uint8)
    for i in prange(n):
        _one(query[i], library, donor, rows[i], aligned[i], site[i], support[i], ties[i], peaks[i])
    return site, support, ties, peaks


def locate(query, library, archive, neighbors):
    rows, aligned = neighbors.rows, neighbors.assignments
    if (
        query.shape != (len(query), PEAKS, 16)
        or library.shape != (len(archive.whole), PEAKS, 16)
        or rows.shape != (len(query), KEEP)
        or aligned.shape != (*rows.shape, PEAKS)
        or not len(query)
        or np.any(rows < -1)
        or np.any(rows >= len(library))
        or aligned.min() < -PEAKS
        or aligned.max() > PEAKS
        or archive.whole[:, 5].max() > ATOMS
        or archive.peak_off.shape != (len(library) * PEAKS + 1,)
        or archive.peak_off[-1] != len(archive.hits)
        or len(archive.hits)
        and archive.hits[:, 1].max() >= ATOMS
    ):
        raise ValueError("unaligned signed reference input")
    donor = Graphs(
        archive.sites,
        archive.whole,
        archive.cut_off,
        archive.cuts,
        archive.mask,
        archive.peak_off,
        archive.hits,
    )
    return Locations(*_batch(query, library, donor, rows, aligned))


def single_edit(delta):
    """Necessary composition condition for one addition, deletion or atom exchange.

    Hydrogen counts remain unfiltered. Redox and ring opening or closure
    preserve heavy counts. Topology and valence are decided by the writer.
    """
    if delta.ndim != 2 or delta.shape[1] != len(ELEMENTS) or delta.dtype.kind != "i":
        raise ValueError("expected signed formula displacement")
    heavy = np.delete(delta, H, axis=1)
    return (np.maximum(heavy, 0).sum(1) <= 1) & (np.minimum(heavy, 0).sum(1) >= -1)


def edges(sid, formula, routes, reference):
    """Sparse owner, measured donor, represented physical branch opportunities."""
    if (
        sid.shape != (len(routes.unknown), KEEP)
        or formula.shape != (*sid.shape, len(ELEMENTS))
        or reference.ndim != 2
        or reference.shape[1] != len(ELEMENTS)
        or routes.owner.shape != routes.group.shape
        or np.any(routes.group < 0)
        or np.any(routes.group >= len(reference))
        or np.any(routes.owner < 0)
        or np.any(routes.owner >= len(sid))
    ):
        raise ValueError("different drawing or observation axis")
    branches = np.flatnonzero(routes.active)
    b, col = np.nonzero(sid[routes.owner[branches]] >= 0)
    branch = branches[b]
    owner = routes.owner[branch]
    group = routes.group[branch]
    delta = reference[group].astype(np.int16) - formula[owner, col].astype(np.int16)
    keep = single_edit(delta)
    return Edges(*(x[keep] for x in (owner, col, group, branch, delta)))
