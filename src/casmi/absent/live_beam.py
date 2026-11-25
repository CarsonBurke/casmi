"""Bounded C3 nomination from incumbent ABSENT predictions and guarded parents."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain, islice, zip_longest
from math import isfinite

import numpy as np

from casmi.absent.evolve import MAX_ATOMS, Parent, _unpack, propose
from casmi.chem import metric_keys
from casmi.generate.delta import DIRECT, ZERO, H, counts, graph_counts, subtract
from casmi.generate.edit_beam import Neighbour, neighbours
from casmi.generate.switch import FP_WORDS, Graph, fingerprint, to_smiles

_MAX_FOUNDERS = 20  # K8 from each DB lane and K4 spectral donors
_GUIDES = 8
_CHILDREN = 6
_CLOSED = 56  # original 48 terminal edits plus its bounded drawing refill
_BRIDGES = 14
_OPEN = 4
_MAX_SCANS = 9
_MAX_PEAKS = 512
_REFILL = 8


@dataclass(frozen=True, slots=True)
class BeamPolicy:
    threshold: float
    width: int = 128
    preserve: int = 32
    limit: int = 25
    founder_limit: int = _MAX_FOUNDERS
    complete_open: bool = False
    terminal_only: bool = False
    open_reserve: int = 0

    def __post_init__(self) -> None:
        if (not 0 <= self.threshold <= 1 or not 1 <= self.width <= 128 or not 0 <= self.preserve <= self.width
                or not 1 <= self.limit <= 25 or not 1 <= self.founder_limit <= _MAX_FOUNDERS
                or (self.complete_open and self.terminal_only)
                or not 0 <= self.open_reserve <= self.limit or (self.open_reserve and not self.complete_open)):
            raise ValueError("invalid live beam threshold or budget")

    def trigger(self, p_absent: float | None) -> bool:
        """Check the unchanged incumbent score before loading founder or spectral records."""
        return p_absent is not None and self.threshold <= p_absent <= 1


@dataclass(frozen=True, slots=True)
class Nominee:
    smiles: str
    key: str
    move: str
    proxy: float


@dataclass(frozen=True, slots=True)
class BeamResult:
    triggered: bool
    keep: int  # number of incumbent rows to retain before appending nominees
    nominees: tuple[Nominee, ...] = ()
    raw: tuple[Nominee, ...] = ()  # exact-key prefix before incumbent deduplication


@dataclass(frozen=True, slots=True)
class _Drawing:
    smiles: str
    move: str
    proxy: float


@dataclass(frozen=True, slots=True)
class BeamRequest:
    p_absent: float | None
    formula: str
    observations: Sequence[tuple[str, np.ndarray]]
    founders: Sequence[Parent]
    incumbent_keys: Sequence[str]
    site_evidence: Mapping[str, np.ndarray] | None = None  # one value per atom in the packed founder graph


@dataclass(slots=True)
class _Draft:
    n: int
    incumbent: set[str]
    capacity: int
    keys: set[str]
    drawings: list[_Drawing]
    continuation: tuple[list[list[Neighbour]], list[list[Neighbour]], np.ndarray, tuple[int, ...], set[str]] | None


@lru_cache(maxsize=256)
def _graph(wire: bytes) -> Graph:
    return _unpack(wire).graph


def _is_key(key: str) -> bool:
    return len(key) == 14 and key.isascii() and key.isalpha() and key.isupper()


def _round_robin(menus: Sequence[Sequence[Neighbour]]) -> Iterator[Neighbour]:
    return (item for band in zip_longest(*menus) for item in band if item is not None)


def _draw(items: Iterable[Neighbour], seen: set[str], limit: int) -> list[_Drawing]:
    drawings = []
    for item in items:
        text = to_smiles(item.graph)
        if text is None or text in seen:
            continue
        seen.add(text)
        drawings.append(_Drawing(text, item.move, item.proxy))
        if len(drawings) == limit:
            break
    return drawings


def _rank(closed: Sequence[_Drawing], bridges: Sequence[_Drawing]) -> list[_Drawing]:
    # Match the first-round issue order and leave the other lane's slots available.
    ranked = [(i + i // 3, item) for i, item in enumerate(closed)]
    ranked.extend((4 * i + 3, item) for i, item in enumerate(bridges))
    return [item for _, item in sorted(ranked, key=lambda row: (row[0], row[1].smiles))]


def _key(groups: Sequence[tuple[Sequence[_Drawing], set[str], int]]) -> list[list[Nominee]]:
    """Read exact keys for each active prefix window with one shared cache lookup per wave."""
    issued: list[list[Nominee]] = [[] for _ in groups]
    cursors = [0] * len(groups)
    while True:
        windows = []
        for i, (drawings, _, limit) in enumerate(groups):
            if len(issued[i]) >= limit or cursors[i] >= len(drawings):
                continue
            start = cursors[i]
            stop = min(len(drawings), start + (limit if not start else _REFILL))
            windows.append((i, drawings[start:stop]))
            cursors[i] = stop
        if not windows:
            return issued
        smiles = list(dict.fromkeys(item.smiles for _, window in windows for item in window))
        keys = dict(zip(smiles, metric_keys(smiles, workers=1).astype(str), strict=True))
        for i, window in windows:
            _, seen_keys, limit = groups[i]
            for item in window:
                key = keys[item.smiles]
                if not _is_key(key) or key in seen_keys:
                    continue
                seen_keys.add(key)
                issued[i].append(Nominee(item.smiles, key, item.move, item.proxy))
                if len(issued[i]) == limit:
                    break


def _observed(observations: Sequence[tuple[str, np.ndarray]]) -> tuple[tuple[str, np.ndarray], ...]:
    return tuple((name, peaks) for name, peaks in islice(observations, _MAX_SCANS)
                 if peaks.ndim == 2 and peaks.shape[1] == 2 and 0 < len(peaks) <= _MAX_PEAKS
                 and np.isfinite(peaks).all() and (peaks >= 0).all())


def _prepare(request: BeamRequest, policy: BeamPolicy) -> BeamResult | _Draft:
    p_absent, formula = request.p_absent, request.formula
    observations, founders, incumbent_keys = request.observations, request.founders, request.incumbent_keys
    n = len(incumbent_keys)
    if n > policy.width:
        raise ValueError("incumbent exceeds the live beam width")
    if not policy.trigger(p_absent):
        return BeamResult(False, n)
    incumbent = set(incumbent_keys)
    if len(incumbent) != n or not all(_is_key(key) for key in incumbent):
        raise ValueError("incumbent must contain distinct exact metric keys")
    capacity = policy.width - min(n, policy.preserve)
    if not capacity:
        return BeamResult(True, n)
    obs = _observed(observations)
    if not obs:
        return BeamResult(True, n)
    try:
        target = counts(formula)
    except (KeyError, ValueError, OverflowError):
        return BeamResult(True, n)
    if min(target) < 0 or not 1 <= sum(target) - target[H] <= MAX_ATOMS:
        return BeamResult(True, n)

    parents = {}
    for parent in islice(founders, policy.founder_limit):
        if not _is_key(parent.key) or not isfinite(parent.prior) or not 0 <= parent.prior <= 1:
            raise ValueError("founders must carry guarded exact keys and finite rank priors in [0, 1]")
        parents.setdefault(parent.key, parent)
    viable = [p for p in parents.values() if p.wire is not None]
    evidence = request.site_evidence or {}
    if evidence and set(evidence).difference(p.key for p in viable):
        raise ValueError("site evidence must name viable founders within the beam budget")
    if not viable:
        return BeamResult(True, n)
    graphs = [_graph(p.wire) for p in viable]
    refs = np.asarray([fingerprint(g.element, g.hs, g.bonds) for g in graphs[:_GUIDES]], dtype=np.uint64).reshape(-1, FP_WORDS)
    no_sites = np.empty(0)
    closed, opened = [], []
    for parent, graph in zip(viable, graphs, strict=True):
        sites = no_sites
        if parent.key in evidence:
            sites = np.asarray(evidence[parent.key])
            if sites.shape != (len(graph),) or sites.dtype.kind != "f" or not np.isfinite(sites).all():
                raise ValueError("site evidence requires one finite floating-point score per founder atom")
        terminals, continuations = [], []
        for item in neighbours(graph, target, 1 if policy.terminal_only else 2, refs, sites, _CHILDREN):
            delta = subtract(target, graph_counts(item.graph))
            if delta == ZERO:
                terminals.append(item)
            elif policy.complete_open and delta in DIRECT:
                continuations.append(item)
        closed.append(terminals)
        opened.append(continuations)

    seen = {p.smiles for p in parents.values()}
    direct = _draw(_round_robin(closed), seen, _CLOSED)
    bridges = [_Drawing(p.smiles, p.kind, p.score) for p in propose(
        viable, formula, obs, limit=_BRIDGES, three_parent=False, seen=seen)]
    seen.update(p.smiles for p in bridges)
    continuation = (opened, closed, refs, target, seen) if policy.complete_open and (any(opened) or any(closed)) else None
    return _Draft(n, incumbent, capacity, set(parents), _rank(direct, bridges), continuation)


def _complete(draft: _Draft, *, label: bool = False) -> list[_Drawing]:
    assert draft.continuation is not None
    opened, closed, refs, target, seen = draft.continuation
    no_sites = np.empty(0)
    # Reaching the target formula still leaves neutral edits. Reuse the existing
    # hop budget, preserving search and issue priority for off-formula legs.
    open_legs = list(islice(_round_robin(opened), _OPEN))
    intermediates = chain(open_legs, islice(_round_robin(closed), _OPEN - len(open_legs)))
    legs = [tuple(neighbours(item.graph, target, 1, refs, no_sites, _CHILDREN))
            for item in intermediates]
    terminal = (item for lane in (legs[:len(open_legs)], legs[len(open_legs):])
                for item in _round_robin(lane) if graph_counts(item.graph) == target)
    drawn = _draw(terminal, seen, _OPEN * _CHILDREN)
    if label:
        return [_Drawing(item.smiles, f"complete:{item.move}", item.proxy) for item in drawn]
    return drawn


def nominate_batch(requests: Sequence[BeamRequest], *, policy: BeamPolicy) -> list[BeamResult]:
    """Resolve one bounded wave of independent gated bags with bulk exact-key lookups."""
    if len(requests) > 64:
        raise ValueError("a live beam wave can hold at most 64 bags")
    prepared = [_prepare(q, policy) for q in requests]
    drafts = [d for d in prepared if isinstance(d, _Draft)]
    prefixes = _key([(d.drawings, d.keys, policy.limit) for d in drafts])
    extend = [(i, d) for i, d in enumerate(drafts)
              if d.continuation is not None and (policy.open_reserve or len(prefixes[i]) < policy.limit)]
    if policy.open_reserve:
        # Keep the first-stage order and displace its tail only for usable new keys.
        continuations = _key([(_complete(d, label=True), d.keys | d.incumbent,
                               max(policy.open_reserve, policy.limit - len(prefixes[i])))
                              for i, d in extend])
        for (i, _), extra in zip(extend, continuations, strict=True):
            del prefixes[i][policy.limit - len(extra):]
            prefixes[i].extend(extra)
    else:
        continuations = _key([(_complete(d), d.keys, policy.limit - len(prefixes[i])) for i, d in extend])
        for (i, _), extra in zip(extend, continuations, strict=True):
            prefixes[i].extend(extra)
    finished = []
    for d, raw in zip(drafts, prefixes, strict=True):
        nominees = tuple(islice((item for item in raw if item.key not in d.incumbent), d.capacity))
        finished.append(BeamResult(True, min(d.n, policy.width - len(nominees)), nominees, tuple(raw)))
    issued = iter(finished)
    return [next(issued) if isinstance(d, _Draft) else d for d in prepared]


def nominate(p_absent: float | None, formula: str, observations: Sequence[tuple[str, np.ndarray]],
             founders: Sequence[Parent], incumbent_keys: Sequence[str], *, policy: BeamPolicy) -> BeamResult:
    """Fill an intact shortlist from a frozen ABSENT probability and ordered guarded founders."""
    request = BeamRequest(p_absent, formula, observations, founders, incumbent_keys)
    return nominate_batch((request,), policy=policy)[0]
