"""Index measured-parent mass changes. The proposed formula need not exist elsewhere."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from casmi.chem import ELEMENT_MASSES, parse_adduct
from casmi.inverse import local_transduction as grammar
from casmi.inverse import observed_search as search


class Moves(NamedTuple):
    owner: np.ndarray
    column: np.ndarray
    rule: np.ndarray
    formula: np.ndarray
    evidence: np.ndarray
    distance: np.ndarray
    narrow: np.ndarray


def _range(ordered, parent, center):
    # Match the original intact neutral mass interval. At an inclusive
    # endpoint move back to the intact mass calculation for final authority.
    width = np.maximum(center * 2e-5, 0.004)
    left = np.searchsorted(ordered, center - parent - width - 1e-10)
    right = np.searchsorted(ordered, center - parent + width + 1e-10, side="right")
    size = right - left
    i = np.repeat(np.arange(len(size)), size)
    r = np.arange(len(i)) + (right - size.cumsum())[i]
    return i, r


def from_observations(anchors, live, measurements, names):
    q, ad, pmz = measurements
    if (
        len(q) == 0
        or len(q) != len(pmz)
        or len(q) != len(ad)
        or q.min() < 0
        or q.max() >= len(live)
        or np.any(np.diff(q) < 0)
        or not np.isfinite(pmz).all()
        or (pmz <= 0).any()
        or ad.min() < 0
        or ad.max() >= len(names)
        or live.ndim != 1
        or np.any(np.diff(live.astype(np.int64)) <= 0)
        or live[0] < 0
        or live[-1] >= len(anchors.sid)
    ):
        raise ValueError("invalid precursor index")
    order = np.argsort(grammar.MASS, kind="stable")
    ordered = grammar.MASS[order]
    width = anchors.sid.shape[1]
    steps = len(ordered)
    accepted = []
    for a in np.unique(ad):
        obs = np.flatnonzero(ad == a)
        idx, col = np.nonzero(anchors.sid[live[q[obs]]] >= 0)
        scans = obs[idx]
        owners = live[q[scans]]
        parents = anchors.mass[owners, col]
        for ch in search.channels(names[a]):
            ion = parse_adduct(ch.adduct)
            centers = ion.neutral_mass(pmz[scans]) - ch.shift / ion.n_mol
            source, rng = _range(ordered, parents, centers)
            if not len(source):
                continue
            rule = order[rng]
            f = anchors.formula[owners[source], col[source]] + grammar.DELTA[rule]
            actual = f @ ELEMENT_MASSES
            c = centers[source]
            w = np.maximum(c * 2e-5, 0.004)
            allowed = (f >= 0).all(1) & ch.allowed(f) & (actual >= c - w) & (actual <= c + w)
            code = (q[scans[source]] * width + col[source]) * steps + rule
            accepted.append(code[allowed])
    indices = np.unique(np.concatenate(accepted)) if accepted else np.empty(0, np.int64)
    parent, rule = np.divmod(indices, steps)
    compact, col = np.divmod(parent, width)
    owner = live[compact]
    formula = anchors.formula[owner, col] + grammar.DELTA[rule]
    ids = np.arange(len(rule))
    grid = search.Inventory(formula @ ELEMENT_MASSES, formula, ids, np.ones_like(ids))
    evidence, distance, narrow = search.evidence(grid, compact, ids, q, ad, pmz, names)
    if not np.isfinite(evidence).all() or not np.isfinite(distance).all():
        raise ValueError("invalid grammar output")
    return Moves(owner, col, rule, formula, evidence, distance, narrow)
