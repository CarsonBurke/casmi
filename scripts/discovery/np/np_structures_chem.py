"""Exact graph witnesses on stored drawings. No candidate generation or rescoring."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, ELEMENTS, hill, metric_keys, morgan_cache, pack_morgan
from casmi.eval.replay import require
from scripts.discovery.frontier_attach import _whole, expand_graph
from scripts.discovery.frontier_ions import rooted
from scripts.discovery.frontier_repair import drawing, graph_arrays, size
from scripts.discovery.site_choice import _moves


@dataclass(frozen=True)
class BondMove:
    """One bridge between a fixed residue and a new site on the other part."""

    residue: str
    source: str
    destination: str
    distance: int
    fixed_atoms: int
    edge: int
    origin: int
    target: int


def atom_name(row):
    name = ELEMENTS[row[0]]
    return name.lower() if row[4] else name


def composition(atoms):
    counts = Counter(ELEMENTS[a[0]] for a in atoms)
    counts["H"] += int(atoms[:, 2].sum())
    return hill(counts)


def distance(adj, root):
    reached = {root: 0}
    fifo = deque([root])
    while fifo:
        node = fifo.popleft()
        for nbr in adj[node]:
            if nbr not in reached:
                reached[nbr] = reached[node] + 1
                fifo.append(nbr)
    return reached


def decode_move(graph, edge, side, dest):
    """Residue formula includes actual hydrogens and no cap at the cut."""
    atoms, ends, _ = graph
    fixed, old = int(ends[edge, 1 - side]), int(ends[edge, side])
    adj = [[] for _ in atoms]
    for i, (x, y) in enumerate(ends):
        if i != edge:
            adj[int(x)].append(int(y))
            adj[int(y)].append(int(x))
    residue, core = distance(adj, fixed), distance(adj, old)
    require(not residue.keys() & core.keys() and dest in core, "invalid bridge witness")
    group = composition(atoms[list(residue)])
    if group == "CH3O" and atoms[fixed, 0] != ELEMENT_INDEX["O"]:
        group += "(C)"
    return BondMove(
        group, atom_name(atoms[old]), atom_name(atoms[dest]), core[dest], len(residue), edge, old, dest
    )


def move_to(graph, target):
    """Exact as-drawn matches, choosing the smallest moved residue then distance."""
    _, moves = _moves(*graph)
    choices = []
    for cert, k, side, dest, _, compact in moves:
        if cert.tobytes() == target:
            move = decode_move(graph, k, side, dest)
            require(move.fixed_atoms == -compact, "wrong detached residue")
            choices.append(move)
    return min(choices, key=lambda m: (m.fixed_atoms, m.distance, m.edge, m.origin, m.target), default=None)


def graph_keys(graph):
    atoms, ends, _ = graph
    element = atoms[:, 0].astype(np.int64)
    skeleton = _whole(element, ends.astype(np.int64), np.ones(len(ends), np.int64)).tobytes()
    return expand_graph(graph, expand=False).original, skeleton


def common_core(a, b):
    """Largest identical H-capped piece from one bridge or a pair of ring cuts."""

    def pieces(x):
        return {part for cut in x.cuts if cut.x for part in (cut.x, cut.y)}

    def pairs(x):
        return {tuple(sorted((cut.x, cut.y))) for cut in x.cuts if cut.order == 1 and cut.x}

    overlap = max(map(size, pieces(a) & pieces(b)), default=0)
    return overlap / max(a.size, b.size), bool(pairs(a) & pairs(b))


class Chemistry:
    """Load distinct spellings in one batch and memoize their pairwise evidence."""

    def __init__(self, smiles_to_keys):
        names = sorted(smiles_to_keys)
        keys = metric_keys(names, workers=1)
        self.keys = {s: k.decode() for s, k in zip(names, keys, strict=True)}
        require(self.keys == smiles_to_keys, "canonical SMILES/key mismatch")
        self.graph = graph_arrays(names)
        self.shape = {s: graph_keys(g) for s, g in self.graph.items()}
        self.formula = {s: composition(g[0]) for s, g in self.graph.items()}
        store = morgan_cache()
        rows = store.rows(pl.Series(names), workers=1)
        idx, _, off = store.arrays()
        require((rows >= 0).all(), "fingerprint row absent")
        self.fps = dict(zip(names, pack_morgan(idx, off, rows), strict=True))
        self.fragments = {}
        self.comparisons = {}
        self.roots = {}

    def one_end(self, a, b):
        """Witness that one fixed side survives with an identical rooted attachment."""
        if self.shape[a][0] == self.shape[b][0] or self.formula[a] != self.formula[b]:
            return False
        for s in (a, b):
            if s not in self.roots:
                self.roots[s] = rooted(self.graph[s])
        return not self.roots[a].isdisjoint(self.roots[b])

    def identity(self, a, b):
        if self.keys[a] != self.keys[b]:
            return "other key"
        if a == b:
            return "exact string"
        if self.shape[a][0] == self.shape[b][0]:
            return "same graph"
        return "different drawing"

    def compare(self, a, b):
        """Compare a proposed first to the truth, retaining directed attachment context."""
        if (a, b) in self.comparisons:
            return self.comparisons[a, b]
        x, y = self.fps[a], self.fps[b]
        sim = float(np.bitwise_count(x & y).sum() / np.bitwise_count(x | y).sum())
        kind, move, core = self.identity(a, b), None, 1.0
        if kind == "other key":
            for s in (a, b):
                if s not in self.fragments:
                    self.fragments[s] = drawing(*self.graph[s])
            core, shared_parts = common_core(self.fragments[a], self.fragments[b])
            if self.formula[a] != self.formula[b]:
                kind = "different formula"
            elif self.shape[a][1] == self.shape[b][1]:
                kind = "same heavy graph"
            elif shared_parts:
                move = move_to(self.graph[a], self.shape[b][0])
                kind = "one endpoint" if move else "same bridge pieces"
            else:
                kind = "core75" if core >= 0.75 else "core50" if core >= 0.5 else "smaller core"
        self.comparisons[a, b] = kind, move, core, sim
        return self.comparisons[a, b]
