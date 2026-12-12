"""Exact elemental routes and array-only tailoring for neutral edit search."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import numpy as np
from numba import njit

from casmi.chem import ELEMENT_INDEX, ELEMENTS, formula_vector, hill, parse_formula
from casmi.generate.edits import EDITS, GROUPS
from casmi.generate.switch import Graph, from_smiles

Delta = tuple[int, ...]
ZERO = (0,) * len(ELEMENTS)
H = ELEMENT_INDEX["H"]
C = ELEMENT_INDEX["C"]
OXYGEN = ELEMENT_INDEX["O"]
N = ELEMENT_INDEX["N"]


@cache
def counts(formula: str) -> Delta:
    return tuple(map(int, formula_vector(parse_formula(formula))))


def add(a: Delta, b: Delta) -> Delta:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def subtract(a: Delta, b: Delta) -> Delta:
    return tuple(x - y for x, y in zip(a, b, strict=True))


def formula_delta(source: str, target: str) -> Delta:
    return subtract(counts(target), counts(source))


def graph_counts(graph: Graph) -> Delta:
    result = np.bincount(graph.element, minlength=len(ELEMENTS))
    result[H] += graph.hs.sum(dtype=np.int64)
    return tuple(map(int, result))


@dataclass(frozen=True)
class Move:
    kind: str
    target: str
    delta: Delta
    replacement: str = ""

    @property
    def name(self) -> str:
        return ":".join(p for p in (self.kind, self.target, self.replacement) if p)


_BASE = tuple(Move(e.kind, e.target, tuple(map(int, formula_vector(e.delta_counts))))
              for e in EDITS if e.kind != "move")
_ATTACH = {e.target: e.delta for e in _BASE if e.kind == "attach"}
MOVES = (*_BASE, *(Move("move", e.target, ZERO) for e in EDITS if e.kind == "move"),
         *(Move("exchange", old, subtract(new_delta, old_delta), new)
           for old, old_delta in _ATTACH.items() for new, new_delta in _ATTACH.items() if old != new))

_BY_DELTA: dict[Delta, list[Move]] = defaultdict(list)
for _move in MOVES:
    _BY_DELTA[_move.delta].append(_move)
DIRECT = {d: tuple(moves) for d, moves in _BY_DELTA.items()}
del _BY_DELTA, _move

# For two nonzero changes, factor the net formula into two elementary tailoring deltas. Zero-delta
# switches or relocations can precede or follow a direct edit. Exact exchanges also include the
# many additional substituents available to the separate catalogue-vocabulary generator.
_BASE_DELTAS = tuple(dict.fromkeys(move.delta for move in _BASE))
_FIRST: dict[Delta, set[Delta]] = defaultdict(set)
for _a in _BASE_DELTAS:
    for _b in _BASE_DELTAS:
        _FIRST[add(_a, _b)].add(_a)
COMPOSED = {d: tuple(sorted(first)) for d, first in _FIRST.items()}
del _FIRST, _a, _b


def source_formulas(target: str, depth: int = 2) -> frozenset[str]:
    """Neutral donor formulas whose signed delta is supported by the requested tailoring depth."""
    if depth not in (1, 2):
        raise ValueError("tailoring depth must be 1 or 2")
    try:
        wanted = counts(target)
    except (ValueError, KeyError):
        return frozenset()
    deltas = {*DIRECT, ZERO}
    if depth == 2:
        deltas.update(COMPOSED)
    formulas = (subtract(wanted, d) for d in deltas)
    return frozenset(hill(dict(zip(ELEMENTS, f, strict=True))) for f in formulas if min(f) >= 0 and sum(f) > f[H])


def planned(delta: Delta, remaining: int) -> Iterator[Move]:
    """One-step commits and viable first legs. The final round emits only the requested formula."""
    yield from DIRECT.get(delta, ())
    if remaining > 1:
        if delta != ZERO and delta in DIRECT:
            yield from DIRECT[ZERO]
        first = COMPOSED.get(delta, ())
        yield from (move for move in _BASE if move.delta != delta and move.delta in first)


@dataclass(frozen=True)
class Bridge:
    """One directed bridge cut with original atom indices on the detached side."""

    anchor: int
    root: int
    side: np.ndarray


@njit(cache=True)
def _component(bonds, anchor, root):
    seen = np.zeros(len(bonds), np.bool_)
    queue = np.empty(len(bonds), np.int64)
    queue[0] = root
    seen[root] = True
    start, end = 0, 1
    while start < end:
        i = queue[start]
        start += 1
        for j in range(len(bonds)):
            if not bonds[i, j] or (i == root and j == anchor) or seen[j]:
                continue
            if j == anchor:
                return queue[:0]
            seen[j] = True
            queue[end] = j
            end += 1
    return np.flatnonzero(seen)


def bridges(graph: Graph) -> Iterator[Bridge]:
    """Both sides of each single bridge, computed once for a parent."""
    anchors, roots = np.nonzero(np.triu(graph.bonds == 1, 1))
    for a, b in zip(anchors.tolist(), roots.tolist(), strict=True):
        side = _component(graph.bonds, a, b)
        if len(side):
            yield Bridge(a, b, side)
            yield Bridge(b, a, np.setdiff1d(np.arange(len(graph)), side, assume_unique=True))


@dataclass(frozen=True)
class Template:
    graph: Graph
    hosts: tuple[int, ...]


@cache
def templates() -> dict[str, Template]:
    out = {}
    for group in GROUPS:
        graph = from_smiles(group.smiles)
        if graph is None:
            raise ValueError(f"unsupported tailoring group: {group.name}")
        hosts = group.hosts if group.smiles[0] == "C" or group.name == "sulfate" else group.hosts & {"C"}
        out[group.name] = Template(graph, tuple(ELEMENT_INDEX[e] for e in sorted(hosts)))
    return out


@njit(cache=True)
def _rooted_match(element, hs, bonds, target_element, target_hs, target_bonds, root):
    """Exact rooted labelled-graph match. Tailoring templates have at most 16 heavy atoms."""
    n = len(element)
    if element[root] != target_element[0] or hs[root] != target_hs[0]:
        return False
    at = np.full(n, -1, np.int32)
    used = np.zeros(n, np.bool_)
    at[0] = root
    used[root] = True
    depth = 1
    while 0 < depth < n:
        if at[depth] >= 0:
            used[at[depth]] = False
        k = at[depth] + 1
        while k < n:
            if not used[k] and element[k] == target_element[depth] and hs[k] == target_hs[depth]:
                ok = True
                for j in range(depth):
                    if bonds[k, at[j]] != target_bonds[depth, j]:
                        ok = False
                        break
                if ok:
                    break
            k += 1
        if k == n:
            at[depth] = -1
            depth -= 1
        else:
            at[depth] = k
            used[k] = True
            depth += 1
    return depth == n


def _detach(graph: Graph, cuts: tuple[Bridge, ...], template: Template) -> Iterator[tuple[Graph, int, Bridge]]:
    target = template.graph
    for cut in cuts:
        if len(cut.side) != len(target) or graph.element[cut.anchor] not in template.hosts:
            continue
        ix = np.ix_(cut.side, cut.side)
        hs = graph.hs[cut.side]
        root = int(np.searchsorted(cut.side, cut.root))
        hs[root] += 1
        if not _rooted_match(graph.element[cut.side], hs, graph.bonds[ix], target.element, target.hs, target.bonds,
                             root):
            continue
        keep = np.ones(len(graph), dtype=bool)
        keep[cut.side] = False
        hs = graph.hs[keep]
        anchor = int(keep[:cut.anchor].sum())
        hs[anchor] += 1
        yield Graph(graph.element[keep], hs, graph.bonds[np.ix_(keep, keep)]), anchor, cut


def _attach(graph: Graph, template: Template, host: int) -> Graph:
    group = template.graph
    n, m = len(graph), len(group)
    element = np.concatenate((graph.element, group.element))
    hs = np.concatenate((graph.hs, group.hs))
    hs[host] -= 1
    hs[n] -= 1
    bonds = np.zeros((n + m, n + m), dtype=np.int8)
    bonds[:n, :n], bonds[n:, n:] = graph.bonds, group.bonds
    bonds[host, n] = bonds[n, host] = 1
    return Graph(element, hs, bonds)


def _hosts(graph: Graph, template: Template) -> np.ndarray:
    return np.flatnonzero((graph.hs > 0) & np.isin(graph.element, template.hosts))


def _redox(graph: Graph, kind: str) -> Iterator[tuple[Graph, tuple[int, ...]]]:
    change = -1 if kind in ("reduce_CC", "ketone_to_alcohol") else 1
    anchors, roots = np.nonzero(np.triu(graph.bonds == (2 if change < 0 else 1), 1))
    for a, b in zip(anchors.tolist(), roots.tolist(), strict=True):
        ea, eb = graph.element[a], graph.element[b]
        if kind.endswith("_CC"):
            if ea != C or eb != C:
                continue
        else:
            c, o = (a, b) if ea == C and eb == OXYGEN else (b, a)
            if graph.element[c] != C or graph.element[o] != OXYGEN or np.count_nonzero(graph.bonds[o]) != 1:
                continue
            if np.any((graph.bonds[c] > 0) & np.isin(graph.element, (N, OXYGEN)) &
                                     (np.arange(len(graph)) != o)):
                continue
        if change > 0 and (graph.hs[a] == 0 or graph.hs[b] == 0):
            continue
        bonds, hs = graph.bonds.copy(), graph.hs.copy()
        bonds[a, b] += change
        bonds[b, a] += change
        hs[a] -= change
        hs[b] -= change
        yield Graph(graph.element, hs, bonds), (a, b)


def tailor(graph: Graph, cuts: tuple[Bridge, ...], move: Move) -> Iterator[tuple[Graph, tuple[int, ...]]]:
    """Products with touched parent atoms, for spectral site localization before certification."""
    if move.kind == "redox":
        yield from _redox(graph, move.target)
        return
    old = templates()[move.target]
    if move.kind == "attach":
        for host in _hosts(graph, old).tolist():
            yield _attach(graph, old, host), (host,)
        return
    for stripped, anchor, cut in _detach(graph, cuts, old):
        if move.kind == "detach":
            yield stripped, (cut.anchor, cut.root)
        elif move.kind == "exchange":
            new = templates()[move.replacement]
            if stripped.element[anchor] in new.hosts:
                yield _attach(stripped, new, anchor), (cut.anchor, cut.root)
        else:
            original = np.setdiff1d(np.arange(len(graph)), cut.side, assume_unique=True)
            for host in _hosts(stripped, old).tolist():
                if host != anchor:
                    yield _attach(stripped, old, host), (cut.anchor, cut.root, int(original[host]))
