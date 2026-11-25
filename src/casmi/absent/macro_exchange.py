"""Formula-exact rooted side exchanges from a signed measured motif bank."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from heapq import nlargest
from itertools import islice, zip_longest
from math import isfinite, log1p
from pathlib import Path

import numpy as np
import polars as pl

from casmi.absent.evolve import (
    MAX_ATOMS,
    Parent,
    Proposal,
    _certificate,
    _Cut,
    _encode_formula,
    _Evidence,
    _members,
    _priority,
)
from casmi.absent.macro_edits import _MAX_LIMIT, _MAX_PARENTS, _MAX_SIDE, _record
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELEMENTS
from casmi.generate.delta import H, counts, graph_counts
from casmi.generate.switch import Graph, to_smiles

_FORMAT = "c3-rooted-motif-bank-v1"
_MOTIFS_PER_GROUP = 16
_MIN_CORE = 6
_FIELDS = ("formula", "host", "root", "element", "hydrogens", "bonds", "support", "certificate")


@dataclass(frozen=True, slots=True)
class _Motif:
    graph: Graph
    root: int
    certificate: bytes
    prior: float


@dataclass(frozen=True, slots=True)
class MotifBank:
    path: Path
    index: dict[tuple[int, int], tuple[_Motif, ...]]


def load_bank(path: Path) -> MotifBank:
    """Verify and index a registered bank directory once per worker."""
    stamp = read_json(path / "bank.json")
    policy = stamp["config"]
    owners = policy["owners"]
    if (policy["format"] != _FORMAT or policy["max_atoms"] != _MAX_SIDE or owners < 1
            or policy["motifs_per_group"] != _MOTIFS_PER_GROUP):
        raise ValueError("unsupported rooted motif bank")
    table = pl.read_parquet(require_digest(path / "motifs.parquet", stamp["outputs"]["motifs.parquet"]), columns=_FIELDS)
    groups: dict[tuple[int, int], list[_Motif]] = defaultdict(list)
    seen = set()
    scale = log1p(owners)
    for formula, host, root, elements, hydrogens, bonds, support, certificate in table.iter_rows():
        code = int(formula)
        n = len(elements)
        if (not 1 <= n <= _MAX_SIDE or not 0 <= root < n or not 0 <= host < len(ELEMENTS) or host == H
                or len(hydrogens) != n or len(bonds) != n * n or not 1 <= support <= owners or not certificate):
            raise ValueError("invalid rooted motif metadata or shape")
        graph = Graph(np.frombuffer(elements, np.int8), np.frombuffer(hydrogens, np.int8),
                      np.frombuffer(bonds, np.int8).reshape(n, n))
        if (np.any((graph.element < 0) | (graph.element >= len(ELEMENTS)) | (graph.element == H))
                or np.any(graph.hs < 0) or np.any((graph.bonds < 0) | (graph.bonds > 3))
                or not np.array_equal(graph.bonds, graph.bonds.T) or graph.bonds.diagonal().any()
                or _encode_formula(graph_counts(graph)) != code):
            raise ValueError("motif arrays disagree with the packed formula or bond encoding")
        key = (code, host)
        identity = (*key, certificate)
        if identity in seen or len(groups[key]) >= _MOTIFS_PER_GROUP:
            raise ValueError("duplicate or unbounded rooted motif group")
        seen.add(identity)
        groups[key].append(_Motif(graph, root, certificate, .2 * log1p(support) / scale))
    return MotifBank(path, {key: tuple(sorted(group, key=lambda m: (-m.prior, m.certificate)))
                            for key, group in groups.items()})


@dataclass(frozen=True, slots=True)
class _Exchange:
    owner: int
    cut: _Cut
    score: float
    motifs: tuple[_Motif, ...]


def _routes(founders: list[Parent], bank: MotifBank, target: int, evidence: _Evidence, limit: int) -> list[_Exchange]:
    ranked = []
    for owner, parent in enumerate(founders):
        record = _record(parent.wire)
        n = len(record.graph)
        options = []
        for cut in record.cuts:
            removed = cut.mask.bit_count()
            core = n - removed
            if removed > _MAX_SIDE or core < max(_MIN_CORE, removed):
                continue
            retained = record.formula - cut.formula
            difference = target - retained
            group = bank.index.get((difference, int(record.graph.element[cut.outside])))
            if not group:
                continue
            incoming = len(group[0].graph)
            if incoming > core or core + incoming > MAX_ATOMS:
                continue
            variants = tuple(motif for motif in group if motif.certificate != cut.rooted)
            if variants:
                score = (_priority(parent.prior, evidence, retained) + .35 * evidence.support(difference)
                         + .15 * min(core / n, core / (core + incoming)))
                options.append(_Exchange(owner, cut, score, variants))
        if options:
            ranked.append(nlargest(2 * limit, options, key=lambda option: option.score + option.motifs[0].prior))
    ranked.sort(key=lambda owner: -(owner[0].score + owner[0].motifs[0].prior))
    return list(islice((route for wave in zip_longest(*ranked) for route in wave if route is not None), 4 * limit))


def _join(core: Graph, anchor: int, motif: _Motif) -> Graph:
    n, m = len(core), len(motif.graph)
    bonds = np.zeros((n + m, n + m), np.int8)
    bonds[:n, :n] = core.bonds
    bonds[n:, n:] = motif.graph.bonds
    bonds[anchor, n + motif.root] = bonds[n + motif.root, anchor] = 1
    return Graph(np.concatenate((core.element, motif.graph.element)), np.concatenate((core.hs, motif.graph.hs)), bonds)


def propose_exchanges(parents: Sequence[Parent], formula: str, observations: Sequence[tuple[str, np.ndarray]],
                      bank: MotifBank, *, limit: int, seen: Collection[str] = ()) -> list[Proposal]:
    """Replace a peripheral founder side while retaining both open-port hydrogen counts."""
    if not 0 <= limit <= _MAX_LIMIT:
        raise ValueError("the exchange lane supports at most 25 nominations")
    if not limit or not formula or not bank.index:
        return []
    try:
        target = counts(formula)
    except (KeyError, OverflowError, ValueError):
        return []
    if min(target) < 0 or not 1 <= sum(target) - target[H] <= MAX_ATOMS:
        return []
    capped = tuple(islice(parents, _MAX_PARENTS))
    eligible = {}
    for parent in capped:
        if parent.wire is None:
            continue
        if not parent.key or not isfinite(parent.prior) or not 0 <= parent.prior <= 1:
            raise ValueError("exchange parents need guarded identities and finite priors in [0, 1]")
        eligible.setdefault(parent.key, parent)
    founders = list(eligible.values())
    spectra = [(name, peaks) for name, peaks in islice(observations, 9)
               if peaks.ndim == 2 and peaks.shape[1] == 2 and 0 < len(peaks) <= 512
               and np.isfinite(peaks).all() and (peaks >= 0).all()]
    routes = _routes(founders, bank, _encode_formula(target), _Evidence(spectra), limit)
    attempts = ((i, motif) for wave in zip_longest(*(route.motifs for route in routes))
                for i, motif in enumerate(wave) if motif is not None)
    cores: dict[int, tuple[Graph, int]] = {}
    known = set(seen).union(parent.smiles for parent in capped)
    diagrams = set()
    proposals = []
    for i, motif in islice(attempts, 8 * limit):
        route = routes[i]
        parent = founders[route.owner]
        if i not in cores:
            graph = _record(parent.wire).graph
            retained = _members(((1 << len(graph)) - 1) ^ route.cut.mask)
            cores[i] = (Graph(graph.element[retained], graph.hs[retained], graph.bonds[np.ix_(retained, retained)]),
                        retained.index(route.cut.outside))
        core, anchor = cores[i]
        exchanged = _join(core, anchor, motif)
        if graph_counts(exchanged) != target:
            raise AssertionError("exchange formula differs from its indexed complement")
        certificate = _certificate(exchanged)
        if certificate and certificate in diagrams:
            continue
        if certificate:
            diagrams.add(certificate)
        drawing = to_smiles(exchanged)
        if drawing is None or "." in drawing or drawing in known:
            continue
        known.add(drawing)
        proposals.append(Proposal(drawing, route.score + motif.prior, (parent.key,), "macro_exchange"))
        if len(proposals) == limit:
            break
    return proposals
