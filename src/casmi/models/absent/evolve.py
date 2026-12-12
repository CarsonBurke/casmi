"""Bounded formula-exact crossover of neutral, connected molecular graphs.

One- and two-port pieces are taken from single-bond bridges. Replacing each
cut by one new single bond preserves both hydrogen counts and atomic valence.
Only formula-complementary routes enter the heaps, and only bounded survivors
are sanitised and drawn. Callers supply independently guarded parent identities
and certify emitted drawings with the competition metric key.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush, nlargest
from itertools import combinations, product
from math import isfinite, sqrt
from struct import Struct

import numpy as np
import polars as pl

from casmi.cache import CACHE, cached_values
from casmi.chem import ELEMENT_MASSES, ELEMENTS, parse_adduct
from casmi.generate.delta import H, bridges, counts, graph_counts
from casmi.generate.switch import Graph, from_smiles, to_smiles
from casmi.structure.certify import certificate, csr

CACHE_PATH = CACHE / "c3-evolve-bridge-graphs-v1"
MAX_ATOMS = 96
_HEADER = Struct("<BHB")  # atoms, edges, directed bridges
_PORT = Struct("<BBH")  # outside atom, inside atom, rooted certificate bytes
_FIELD_BITS = 16
_FORMULA_BYTES = len(ELEMENTS) * (_FIELD_BITS // 8)
_WEIGHTS = tuple(1 << (_FIELD_BITS * i) for i in range(len(ELEMENTS)))
_H_SHIFT = _FIELD_BITS * H
_H_MASS = ELEMENT_MASSES[H]
_SMALL_ROOTED = 12


@dataclass(frozen=True, slots=True)
class Parent:
    smiles: str
    key: str
    prior: float  # comparable [0, 1] score or rank fraction
    wire: bytes | None


@dataclass(frozen=True, slots=True)
class Proposal:
    smiles: str
    score: float
    parents: tuple[str, ...]
    kind: str


@dataclass(frozen=True, slots=True)
class _Cut:
    outside: int
    root: int
    mask: int
    formula: int
    rooted: bytes


@dataclass(frozen=True, slots=True)
class _Record:
    graph: Graph
    formula: int
    cuts: tuple[_Cut, ...]


def _encode_formula(vector: Sequence[int]) -> int:
    # Even three 96-atom pieces with int8 hydrogen counts cannot overflow a digit.
    return sum(n * place for n, place in zip(vector, _WEIGHTS, strict=True))


def _mass(formula: int) -> float:
    return sum(((formula >> (_FIELD_BITS * i)) & 0xFFFF) * weight for i, weight in enumerate(ELEMENT_MASSES))


def _certificate(graph: Graph, root: int | None = None) -> bytes:
    at, to = np.nonzero(np.triu(graph.bonds, 1))
    off, nbr, order = csr(len(graph), np.column_stack((at, to)), graph.bonds[at, to])
    labels = graph.element.astype(np.int64) << 8 | graph.hs.astype(np.int64)
    if root is not None:
        labels[root] |= 1 << 12
    return certificate(labels, off, nbr, order, radix=4).astype("<u2").tobytes()


def _build_wire(smiles: str) -> bytes | None:
    try:
        graph = from_smiles(smiles)
    except (RuntimeError, ValueError):
        return None
    if graph is None or not 1 <= len(graph) <= MAX_ATOMS or H in graph.element or np.any(graph.bonds > 3):
        return None
    a, b = np.nonzero(np.triu(graph.bonds, 1))
    edges = np.column_stack((a, b, graph.bonds[a, b])).astype(np.uint8)
    n = len(graph)
    mask_bytes = (n + 7) // 8
    atomic = [_WEIGHTS[int(e)] + (int(h) << _H_SHIFT) for e, h in zip(graph.element, graph.hs, strict=True)]
    packed = []
    for cut in bridges(graph):
        atoms = cut.side.tolist()
        mask = sum(1 << atom for atom in atoms)
        formula = sum(atomic[atom] for atom in atoms)
        rooted = b""
        if len(atoms) <= _SMALL_ROOTED:
            piece = Graph(graph.element[atoms], graph.hs[atoms], graph.bonds[np.ix_(atoms, atoms)])
            rooted = _certificate(piece, atoms.index(cut.root))
        packed.append(_PORT.pack(cut.anchor, cut.root, len(rooted)) + mask.to_bytes(mask_bytes, "little")
                      + formula.to_bytes(_FORMULA_BYTES, "little") + rooted)
    return b"".join((_HEADER.pack(n, len(edges), len(packed)), graph.element.tobytes(), graph.hs.tobytes(),
                     edges.tobytes(), sum(atomic).to_bytes(_FORMULA_BYTES, "little"), *packed))


def _build_many(smiles: list[str]) -> list[tuple[bytes | None]]:
    return [(_build_wire(drawing),) for drawing in smiles]


def prepare_parents(smiles: Iterable[str], workers: int) -> dict[str, bytes | None]:
    """Read or extend the shared bridge record store for the distinct input drawings."""
    rows = cached_values(CACHE_PATH, list(smiles), _build_many, {"wire": pl.Binary}, workers)
    return dict(rows.iter_rows())


def _unpack(wire: bytes) -> _Record:
    n, m, length = _HEADER.unpack_from(wire)
    off = _HEADER.size
    element, hs = np.frombuffer(wire, np.int8, 2 * n, off).reshape(2, n)
    a, b, order = np.frombuffer(wire, np.uint8, 3 * m, off + 2 * n).reshape(m, 3).T
    bonds = np.zeros((n, n), np.int8)
    bonds[a, b] = bonds[b, a] = order
    off += 2 * n + 3 * m
    formula = int.from_bytes(wire[off:off + _FORMULA_BYTES], "little")
    off += _FORMULA_BYTES
    size = (n + 7) // 8
    cuts = []
    for _ in range(length):
        outside, root, cert_size = _PORT.unpack_from(wire, off)
        off += _PORT.size
        mask = int.from_bytes(wire[off:off + size], "little")
        off += size
        part = int.from_bytes(wire[off:off + _FORMULA_BYTES], "little")
        off += _FORMULA_BYTES
        cuts.append(_Cut(outside, root, mask, part, wire[off:off + cert_size]))
        off += cert_size
    if off != len(wire):
        raise ValueError("trailing bytes in C3 crossover bridge record")
    return _Record(Graph(element, hs, bonds), formula, tuple(cuts))


class _Evidence:
    def __init__(self, spectra: Sequence[tuple[str, np.ndarray]]):
        self.scans = []
        for name, peaks in spectra:
            adduct = parse_adduct(name)
            if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1 or not len(peaks):
                continue
            mz, intensity = peaks[np.argsort(peaks[:, 0], kind="stable")].T
            self.scans.append((mz - adduct.ion_mz(0.0), intensity))
        self.seen: dict[int, float] = {}

    def support(self, formula: int) -> float:
        if formula not in self.seen:
            target = _mass(formula) + np.array([-_H_MASS, 0.0, _H_MASS])
            highest = 0.0
            for mz, weights in self.scans:
                at = np.searchsorted(mz, target - .02).clip(max=len(mz) - 1)
                is_match = np.abs(mz[at] - target) <= .02
                highest = max(highest, float(weights[at[is_match]].max(initial=0)))
            self.seen[formula] = sqrt(highest)
        return self.seen[formula]


@dataclass(frozen=True, slots=True)
class _Piece:
    owner: int
    mask: int
    ports: tuple[int, ...]
    outside: tuple[int, ...]
    score: float


def _priority(prior: float, evidence: _Evidence, formula: int) -> float:
    return .45 * prior + evidence.support(formula)


def _add_sides(records: list[_Record], parents: list[Parent], evidence: _Evidence, target: int
               ) -> dict[int, list[list[_Piece]]]:
    # Alias one rooted piece across donors while retaining enough independent
    # aliases to assign every port of a three-parent product to a different donor.
    aliases = defaultdict(dict)
    for owner, (record, parent) in enumerate(zip(records, parents, strict=True)):
        for cut in record.cuts:
            if cut.formula >= target:
                continue
            outside = int(record.graph.element[cut.outside])
            identity = (cut.rooted, outside) if cut.rooted else (owner, cut.mask, cut.root, outside)
            owners = aliases[cut.formula].setdefault(identity, {})
            if owner not in owners:
                owners[owner] = _Piece(owner, cut.mask, (cut.root,), (outside,),
                                       _priority(parent.prior, evidence, cut.formula))
    groups = {}
    for formula, by_identity in aliases.items():
        options = [nlargest(3, owners.values(), key=lambda p: p.score) for owners in by_identity.values()]
        groups[formula] = sorted(options, key=lambda pp: -pp[0].score)
    return groups


def _complements(codes: list[int], groups: dict[int, list[list[_Piece]]], formula: int
                 ) -> Iterator[tuple[list[list[_Piece]], list[list[_Piece]], bool]]:
    for i in range(bisect_right(codes, formula // 2)):
        left = codes[i]
        right = formula - left
        if right in groups:
            yield groups[left], groups[right], left == right


def _cores(records: list[_Record], parents: list[Parent], evidence: _Evidence, target: int
           ) -> Iterator[tuple[int, _Piece]]:
    for owner, (record, parent) in enumerate(zip(records, parents, strict=True)):
        all_atoms = (1 << len(record.graph)) - 1
        # A two-port core retains the scaffold between two peripheral bridges.
        # Choose bridge sides by spectral support of their retained complements.
        sides = [c for c in record.cuts if c.mask.bit_count() * 2 <= len(record.graph)]
        sides = nlargest(12, sides, key=lambda c: evidence.support(record.formula - c.formula))
        seen = set()
        for left, right in combinations(sides, 2):
            if left.mask & right.mask:
                continue
            keep = all_atoms ^ (left.mask | right.mask)
            if not keep or not (keep & (1 << left.outside) and keep & (1 << right.outside)):
                continue
            identity = keep, *sorted((left.outside, right.outside))
            if identity in seen:
                continue
            seen.add(identity)
            formula = record.formula - left.formula - right.formula
            remaining = target - formula
            if remaining > 0:
                roots = (left.outside, right.outside)
                outside = (int(record.graph.element[left.root]), int(record.graph.element[right.root]))
                yield remaining, _Piece(owner, keep, roots, outside, _priority(parent.prior, evidence, formula))


def _pair_stream(left: list[list[_Piece]], right: list[list[_Piece]], symmetric: bool,
                 core: _Piece | None = None) -> Iterator[tuple[float, list[_Piece], list[_Piece], _Piece | None]]:
    """Best-first Cartesian join with a frontier linear in row count."""
    heap = []

    def push(i: int, j: int) -> None:
        if i < len(left) and j < len(right):
            score = left[i][0].score + right[j][0].score
            score = score / 2 if core is None else (score + core.score) / 3
            heappush(heap, (-score, i, j))

    push(0, 0)
    while heap:
        score, i, j = heappop(heap)
        if j == (i if symmetric else 0):
            push(i + 1, i + 1 if symmetric else 0)
        push(i, j + 1)
        yield -score, left[i], right[j], core


def _routes(records: list[_Record], parents: list[Parent], evidence: _Evidence, target: int, limit: int,
            three_parent: bool) -> tuple[list[Iterator], list[Iterator]]:
    groups = _add_sides(records, parents, evidence, target)
    codes = sorted(groups)
    pairs = [_pair_stream(*args) for args in _complements(codes, groups, target)]
    if not three_parent or len(records) < 3:
        return pairs, []
    # Distinct cores often retain the same formula. Build the complement index
    # once for every residual they ask for.
    complements = {}

    def routes_with_mates():
        for formula, core in _cores(records, parents, evidence, target):
            if formula not in complements:
                complements[formula] = list(_complements(codes, groups, formula))
            for left, right, symmetric in complements[formula]:
                yield left, right, symmetric, core

    shortlist = nlargest(2 * limit, routes_with_mates(), key=lambda r: r[0][0][0].score + r[1][0][0].score + r[3].score)
    triples = [_pair_stream(*args) for args in shortlist]
    return pairs, triples


def _unique_owners(left: list[_Piece], right: list[_Piece], core: _Piece | None) -> tuple[_Piece, ...] | None:
    best, score = None, -np.inf
    unavailable = -1 if core is None else core.owner
    for a, b in product(left, right):
        if a.owner != b.owner and unavailable not in (a.owner, b.owner) and a.score + b.score > score:
            best, score = (a, b), a.score + b.score
    if best is not None and core is not None:
        return core, *best
    return best


def _members(mask: int) -> list[int]:
    members = []
    while mask:
        low = mask & -mask
        members.append(low.bit_length() - 1)
        mask ^= low
    return members


def _assemble(records: list[_Record], pieces: tuple[_Piece, ...]) -> tuple[Graph, float]:
    atoms = [_members(piece.mask) for piece in pieces]
    offsets = np.cumsum([0, *(len(side) for side in atoms)])
    size = int(offsets[-1])
    element, hs = np.empty(size, np.int8), np.empty(size, np.int8)
    bonds = np.zeros((size, size), np.int8)
    ports = []
    for i, (piece, side) in enumerate(zip(pieces, atoms, strict=True)):
        source = records[piece.owner].graph
        start, stop = offsets[i:i + 2]
        element[start:stop], hs[start:stop] = source.element[side], source.hs[side]
        bonds[start:stop, start:stop] = source.bonds[np.ix_(side, side)]
        ports.append(tuple(int(start + side.index(p)) for p in piece.ports))
    attached = 0.0
    for i, a in enumerate(ports[0]):
        b = ports[i + 1][0]
        bonds[a, b] = bonds[b, a] = 1
        attached += (element[b] == pieces[0].outside[i]) + int(element[a] == pieces[i + 1].outside[0])
    return Graph(element, hs, bonds), attached / (2 * len(ports[0]))


def _emit(streams: list[Iterator], records: list[_Record], parents: list[Parent], target: tuple[int, ...],
          seen: set[str], seen_graphs: set[bytes], limit: int) -> Iterator[Proposal]:
    heap = []
    for i, stream in enumerate(streams):
        row = next(stream, None)
        if row is not None:
            heappush(heap, (-row[0], i, row))
    menu_limit = 24 * limit
    for _ in range(menu_limit):
        if not heap:
            break
        _, i, (_, left, right, core) = heappop(heap)
        nxt = next(streams[i], None)
        if nxt is not None:
            heappush(heap, (-nxt[0], i, nxt))
        pieces = _unique_owners(left, right, core)
        if pieces is None:
            continue
        orientations = (pieces,) if core is None else (pieces, (pieces[0], pieces[2], pieces[1]))
        for arrangement in orientations:
            graph, typing = _assemble(records, arrangement)
            if graph_counts(graph) != target:
                raise AssertionError("crossover formula index admitted a non-complementary route")
            identity = _certificate(graph)
            if identity in seen_graphs:
                continue
            if identity:
                seen_graphs.add(identity)
            smiles = to_smiles(graph)
            if smiles is None or smiles in seen:
                continue
            seen.add(smiles)
            score = sum(p.score for p in arrangement) / len(arrangement) + .06 * typing
            keys = tuple(parents[p.owner].key for p in arrangement)
            yield Proposal(smiles, score, keys, "cross2" if core is None else "cross3")


def propose(parents: Sequence[Parent], formula: str, spectra: Sequence[tuple[str, np.ndarray]], *, limit: int = 96,
            three_parent: bool = True, seen: Collection[str] = ()) -> list[Proposal]:
    """Nominate exact-formula products from distinct guarded parents, in bounded priority order.

    The expensive graph conversion only follows composition, owner and drawing
    checks. Keep both two- and three-parent routes in a query's slate when
    available. The returned cap counts drawings. Metric-key dedup runs at the
    caller's candidate-table boundary alongside earlier rounds and base draws.
    """
    if limit < 1 or len(parents) < 2:
        return []
    viable = [p for p in parents if p.wire is not None]
    if any(not isfinite(p.prior) or not 0 <= p.prior <= 1 or not p.key for p in viable):
        raise ValueError("each crossover parent needs a finite prior in [0, 1] and a guarded identity")
    unique = {}
    for parent in sorted(viable, key=lambda p: -p.prior):
        unique.setdefault(parent.key, parent)
    selected = list(unique.values())
    if len(selected) < 2:
        return []
    try:
        target = counts(formula)
    except (ValueError, KeyError, OverflowError):
        return []
    if any(n < 0 for n in target) or not 1 <= sum(target) - target[H] <= MAX_ATOMS:
        return []
    records = [_unpack(p.wire) for p in selected]
    pair_routes, triple_routes = _routes(records, selected, _Evidence(spectra), _encode_formula(target), limit, three_parent)
    known = set(seen) | {p.smiles for p in parents}
    certificates = set()
    lanes = [_emit(routes, records, selected, target, known, certificates, limit) for routes in (pair_routes, triple_routes)]
    # The first two nominations in each three slots come from simple joins.
    # Limit the dominance of any one pair/triple of founder identities, then
    # fall back to its unused proposals if fewer families are available.
    max_family = max(4, limit // 6)
    families = Counter()
    selected_rows, overflow = [], []
    exhausted = [False, False]
    attempt = 0
    while len(selected_rows) < limit and not all(exhausted) and attempt < 3 * limit:
        lane = (attempt % 3) == 2
        attempt += 1
        if exhausted[lane]:
            lane = not lane
        item = next(lanes[lane], None)
        if item is None:
            exhausted[lane] = True
            continue
        family = tuple(sorted(item.parents))
        families[family] += 1
        (selected_rows if families[family] <= max_family else overflow).append(item)
    selected_rows.extend(overflow[:limit - len(selected_rows)])
    return sorted(selected_rows, key=lambda row: -row.score)
