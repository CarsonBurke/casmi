"""Retrieve catalogue parents from measured precursor channels and exact edit deltas.

All local edits sharing a composition change use one interval and one evidence
calculation per target composition. The target has no catalogue address here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi import chem
from casmi.inverse import local_transduction as law
from casmi.inverse import observed_search as search

DELTA, INDEX = np.unique(law.DELTA, return_inverse=True, axis=0)
RULES = tuple(law.ALL[INDEX.ravel() == i] for i in range(len(DELTA)))
SHIFT = DELTA @ chem.ELEMENT_MASSES


@dataclass(frozen=True, slots=True)
class Parents:
    sid: np.ndarray
    off: np.ndarray
    groups: np.ndarray
    masses: np.ndarray


def inventory(grid, admitted, banned):
    """Intersect a public source selection with the representative prefix and global veto."""
    if (
        admitted.dtype.kind != "i"
        or admitted.ndim != 1
        or np.any(admitted[1:] <= admitted[:-1])
        or (len(admitted) and (admitted[0] < 0 or admitted[-1] >= grid.off[-1]))
        or np.any(np.diff(banned) <= 0)
    ):
        raise ValueError("invalid parent inventory")
    sid = np.setdiff1d(admitted, banned, assume_unique=True)
    group = np.searchsorted(grid.off, sid, side="right") - 1
    keep = sid < grid.off[group] + grid.reps[group]
    sid, group = sid[keep], group[keep]
    start = np.flatnonzero(np.r_[True, np.diff(group) > 0]) if len(sid) else np.empty(0, np.int64)
    group = group[start]
    mass = grid.mass[group]
    if not np.all(np.diff(mass) >= 0):
        raise ValueError("unordered precursor index")
    return Parents(sid.astype(np.int32), np.r_[start, len(sid)], group, mass)


@dataclass(frozen=True, slots=True)
class Routes:
    owner: np.ndarray  # one row per distinct (owner, target formula)
    formula: np.ndarray
    evidence: np.ndarray
    parent: np.ndarray  # each row below points to one formula branch above
    shift: np.ndarray
    branch: np.ndarray
    costs: np.ndarray


def _intervals(grid, index, channel, measured):
    """Preserve the target-side 20 ppm / .004 Da window, even for a large atom replacement."""
    carrier = chem.parse_adduct(channel.adduct)
    neutral = carrier.neutral_mass(measured) - channel.shift / carrier.n_mol
    half = np.maximum(20e-6 * neutral, 0.004)
    parent = neutral[:, None] - SHIFT
    lo = np.searchsorted(index.masses, (parent - half[:, None]).ravel())
    hi = np.searchsorted(index.masses, (parent + half[:, None]).ravel(), side="right")
    lengths = hi - lo
    origins = np.repeat(np.arange(len(lo)), lengths)
    hits = np.arange(len(origins)) + (hi - lengths.cumsum())[origins]
    which, shift = np.divmod(origins, len(SHIFT))
    formula = grid.formula[index.groups[hits]].astype(np.int16) + DELTA[shift]
    valid = (formula >= 0).all(1) & (formula[:, 0] > 0) & channel.allowed(formula)
    return which[valid], hits[valid], shift[valid]


def _plans(grid, index, q, ad, pmz, vocab):
    events = []
    for k in np.unique(ad):
        scans = np.flatnonzero(ad == k)
        for channel in search.channels(vocab[k]):
            origin, hit, shift = _intervals(grid, index, channel, pmz[scans])
            # Several measurements and carriers can support one physical proposal.
            events.append((q[scans[origin]] * len(index.groups) + hit) * len(SHIFT) + shift)
    unique = np.unique(np.concatenate(events))
    pair, shift = np.divmod(unique, len(SHIFT))
    owner, parent = np.divmod(pair, len(index.groups))
    return owner, parent, shift


def _score(grid, index, q, ad, pmz, vocab, depth):
    owner, parent, shift = _plans(grid, index, q, ad, pmz, vocab)
    targets = grid.formula[index.groups[parent]].astype(np.int16) + DELTA[shift]
    if len(q) > 32767:
        raise ValueError("unexpected measurement tile")
    # Use exact count vectors, with no hash collisions or privileged target formula.
    keys = np.column_stack((owner.astype(np.int16), targets))
    _, first, branch = np.unique(
        keys.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel(),
        return_index=True,
        return_inverse=True,
    )
    # search.evidence needs owners sorted and consecutive on the measurement side.
    order = np.argsort(first)
    first = first[order]
    branch = np.argsort(order)[branch.ravel()]
    owner, formula = owner[first], targets[first]
    mass = formula @ chem.ELEMENT_MASSES
    costs = index.off[parent + 1] - index.off[parent]
    projected = search.Inventory(mass, formula, np.empty(0), np.empty(0))
    evidence, _, _ = search.evidence(projected, owner, np.arange(len(owner)), q, ad, pmz, vocab)
    if not np.isfinite(evidence).all():
        raise ValueError("unpriced formula")
    if depth and len(owner):
        order = np.lexsort((np.arange(len(owner)), -evidence, owner))
        start = np.flatnonzero(np.r_[True, np.diff(owner[order]) != 0])
        rank = np.arange(len(owner)) - np.repeat(start, np.diff(np.r_[start, len(order)]))
        keep = np.zeros(len(owner), bool)
        keep[order[rank < depth]] = True
        mask = keep[branch]
        branch = keep.cumsum()[branch[mask]] - 1
        owner, formula, evidence = owner[keep], formula[keep], evidence[keep]
        parent, shift, costs = parent[mask], shift[mask], costs[mask]
    return Routes(owner, formula, evidence, parent, shift, branch, costs)


def routes(grid, index, observed, batch, *, depth=0, block=32):
    """Yield disjoint contiguous owner tiles, including unindexed target compositions."""
    if depth < 0 or block < 1:
        raise ValueError("invalid route budget")
    if batch is None or not len(index.groups):
        return
    live = np.flatnonzero(observed)
    if not np.array_equal(observed[live], np.diff(batch.owner_offsets)):
        raise ValueError("raw owner mismatch")
    q, ad, pmz = search.measurements(batch)
    for a in range(0, len(live), block):
        sel = slice(*np.searchsorted(q, (a, a + block)))
        out = _score(grid, index, q[sel] - a, ad[sel], pmz[sel], batch._vocab, depth)
        yield Routes(
            live[out.owner + a], out.formula, out.evidence, out.parent, out.shift, out.branch, out.costs
        )
