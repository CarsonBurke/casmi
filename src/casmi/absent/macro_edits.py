"""Bounded structure-ID proposals from cached single-bond bridge fragments."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from heapq import nlargest
from itertools import islice, zip_longest
from math import isfinite

import numpy as np

from casmi.absent.evolve import (
    _H_SHIFT,
    MAX_ATOMS,
    Parent,
    Proposal,
    _assemble,
    _certificate,
    _Cut,
    _encode_formula,
    _Evidence,
    _members,
    _Piece,
    _priority,
    _Record,
    _unpack,
)
from casmi.chem import ELEMENT_INDEX
from casmi.generate.delta import H, counts, graph_counts
from casmi.generate.switch import Graph, to_smiles

_MAX_PARENTS = 20
_MAX_SIDE = 16
_MAX_LIMIT = 25
_H_UNIT = 1 << _H_SHIFT
_CARBON = ELEMENT_INDEX["C"]
_HOSTS = tuple(ELEMENT_INDEX[element] for element in ("C", "N", "O", "S"))


@lru_cache(maxsize=256)
def _record(wire: bytes) -> _Record:
    return _unpack(wire)


@dataclass(frozen=True, slots=True)
class _Route:
    owner: int
    donor: int
    cut: _Cut
    score: float
    kind: str


def _routes(records: list[_Record], parents: list[Parent], evidence: _Evidence, target: int,
            limit: int) -> list[_Route]:
    needed = [target - record.formula + _H_UNIT for record in records]
    wanted = {formula for formula in needed if formula > 0}
    side_index: dict[int, dict[tuple, dict[int, _Cut]]] = defaultdict(dict)
    by_owner: dict[tuple[str, int], list[_Route]] = defaultdict(list)
    for owner, (record, parent) in enumerate(zip(records, parents, strict=True)):
        graph = record.graph
        for cut in record.cuts:
            core_formula = record.formula - cut.formula
            if core_formula + _H_UNIT == target:
                score = _priority(parent.prior, evidence, core_formula)
                by_owner["macro_drop", owner].append(_Route(owner, owner, cut, score, "macro_drop"))
            size = cut.mask.bit_count()
            if size > _MAX_SIDE:
                continue
            if cut.formula in wanted:
                outside = int(graph.element[cut.outside])
                identity = (cut.rooted, outside) if cut.rooted else (owner, cut.mask, cut.root)
                side_index[cut.formula].setdefault(identity, {}).setdefault(owner, cut)
            if record.formula == target and 2 <= size <= len(graph) // 2:
                score = _priority(parent.prior, evidence, core_formula) + .25 * evidence.support(cut.formula)
                by_owner["macro_move", owner].append(_Route(owner, owner, cut, score, "macro_move"))

    for owner, formula in enumerate(needed):
        if formula not in side_index or not np.any(records[owner].graph.hs > 0):
            continue
        own = _priority(parents[owner].prior, evidence, records[owner].formula - _H_UNIT)
        for aliases in side_index[formula].values():
            donors = (i for i in aliases if i != owner)
            donor = max(donors, key=lambda i: parents[i].prior, default=None)
            if donor is None:
                continue
            cut = aliases[donor]
            if cut.mask.bit_count() + len(records[owner].graph) > MAX_ATOMS:
                continue
            score = (own + _priority(parents[donor].prior, evidence, formula)) / 2
            by_owner["macro_attach", owner].append(_Route(owner, donor, cut, score, "macro_attach"))

    families: dict[str, list[list[_Route]]] = defaultdict(list)
    for (kind, _), routes in by_owner.items():
        families[kind].append(nlargest(2 * limit, routes, key=lambda route: route.score))
    lanes = [
        (route for level in zip_longest(*sorted(groups, key=lambda group: -group[0].score))
         for route in level if route is not None)
        for groups in families.values()
    ]
    return list(islice(
        (route for level in zip_longest(*lanes) for route in level if route is not None), 4 * limit,
    ))


def _sites(records: list[_Record], route: _Route) -> Iterator[int]:
    cut = route.cut
    if route.kind == "macro_drop":
        yield cut.outside
        return
    donor = records[route.donor].graph
    graph = records[route.owner].graph
    original = int(donor.element[cut.outside])
    compatible = _HOSTS if donor.element[cut.root] == _CARBON else (original,)
    # An existing host H provides the bond valence. The original linkage's element and
    # local hydrogen count break ties before considering its compatible alternative types.
    candidates = np.flatnonzero((graph.hs > 0) & np.isin(graph.element, compatible))
    if route.kind == "macro_move":
        candidates = [int(i) for i in candidates if i != cut.outside and not ((cut.mask >> int(i)) & 1)]
    preferred = int(donor.hs[cut.outside]) + 1
    order = sorted(candidates, key=lambda i: (graph.element[i] != original, abs(int(graph.hs[i]) - preferred), i))
    yield from map(int, order)


def _product(records: list[_Record], route: _Route, site: int) -> Graph:
    graph = records[route.owner].graph
    cut = route.cut
    all_atoms = (1 << len(graph)) - 1
    if route.kind == "macro_drop":
        kept = _members(all_atoms ^ cut.mask)
        hs = graph.hs[kept]
        hs[kept.index(site)] += 1
        return Graph(graph.element[kept], hs, graph.bonds[np.ix_(kept, kept)])
    if route.kind == "macro_move":
        bonds, hs = graph.bonds.copy(), graph.hs.copy()
        bonds[cut.outside, cut.root] = bonds[cut.root, cut.outside] = 0
        bonds[site, cut.root] = bonds[cut.root, site] = 1
        hs[cut.outside] += 1
        hs[site] -= 1
        return Graph(graph.element, hs, bonds)
    donor = records[route.donor].graph
    left = _Piece(route.owner, all_atoms, (site,), (int(donor.element[cut.root]),), route.score)
    right = _Piece(route.donor, cut.mask, (cut.root,), (int(donor.element[cut.outside]),), route.score)
    joined, _ = _assemble(records, (left, right))
    # The whole founder occupies the first block in the same atom order.
    joined.hs[site] -= 1
    return joined


def propose_macros(parents: Sequence[Parent], formula: str, observations: Sequence[tuple[str, np.ndarray]], *,
                   limit: int, seen: Collection[str] = ()) -> list[Proposal]:
    """Nominate exact-formula attachments, capped deletions and peripheral relocations."""
    if not 0 <= limit <= _MAX_LIMIT:
        raise ValueError("the macro lane supports at most 25 nominations")
    if not limit or not formula:
        return []
    try:
        wanted = counts(formula)
    except (KeyError, OverflowError, ValueError):
        return []
    if min(wanted) < 0 or not 1 <= sum(wanted) - wanted[H] <= MAX_ATOMS:
        return []
    founders = tuple(islice(parents, _MAX_PARENTS))
    viable = {}
    for parent in founders:
        if parent.wire is None:
            continue
        if not parent.key or not isfinite(parent.prior) or not 0 <= parent.prior <= 1:
            raise ValueError("macro parents need guarded identities and finite priors in [0, 1]")
        viable.setdefault(parent.key, parent)
    selected = list(viable.values())
    records = [_record(parent.wire) for parent in selected]
    spectra = [(name, peaks) for name, peaks in islice(observations, 9)
               if peaks.ndim == 2 and peaks.shape[1] == 2 and 0 < len(peaks) <= 512
               and np.isfinite(peaks).all() and (peaks >= 0).all()]
    routes = _routes(records, selected, _Evidence(spectra), _encode_formula(wanted), limit)
    streams = [_sites(records, route) for route in routes]
    attempts = ((route, site) for wave in zip_longest(*streams)
                for route, site in zip(routes, wave, strict=True) if site is not None)
    known = set(seen).union(parent.smiles for parent in founders)
    issued = []
    diagrams = set()
    for route, site in islice(attempts, 8 * limit):
        graph = _product(records, route, site)
        if graph_counts(graph) != wanted:
            raise AssertionError("macro proposal formula differs from its exact route")
        certificate = _certificate(graph)
        if certificate and certificate in diagrams:
            continue
        if certificate:
            diagrams.add(certificate)
        drawing = to_smiles(graph)
        if drawing is None or drawing in known:
            continue
        known.add(drawing)
        owners = (selected[route.owner].key,)
        if route.donor != route.owner:
            owners += (selected[route.donor].key,)
        issued.append(Proposal(drawing, route.score, owners, route.kind))
        if len(issued) == limit:
            break
    return issued
