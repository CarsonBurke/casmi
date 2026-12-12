"""Deep drawn-graph search. Only projected dictionaries, scores and individual spectra enter."""

from __future__ import annotations

import hashlib
import heapq
import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi.structure.certify import certificate, csr_of
from scripts.discovery.assembly_search_index import sparse
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.cross_source_mixed import Mixed, affinity
from scripts.discovery.cross_source_search import internal_evidence, ion_axis, mass_matches
from scripts.discovery.far_proposer import decode, product, spelling
from scripts.discovery.far_proposer_grammar import SITE, require
from scripts.discovery.parent_rank import Parts, rescore
from scripts.discovery.ring_assembly import ring_identity
from scripts.discovery.ring_assembly_search import _by_bound, secondary

DEPTH = 128
SCALE = math.lcm(*range(1, DEPTH + 1))
TEXT = (
    "parent",
    "bridge",
    "ring",
    "mixed",
    "pure",
    "new_bridge",
    "new_parent",
    "new_mixed",
    "graph25",
    "graph128",
    "distal",
)
TRACES = ("codes_bridge", "codes_ring", "codes_mixed", "codes_new_bridge", "codes_new_mixed")
COUNTS = ("n_bridge", "n_ring", "n_mixed", "ring_visits", "n_pure")


class Drawing(NamedTuple):
    key: bytes
    code: int
    smiles: str


@njit(cache=True)
def _join(a, b):
    """Decode both rooted certificates directly into a single CSR, with one allocation per field."""
    n, m = int(a[0]), int(b[0])
    labels = np.empty(n + m, np.int64)
    ends = np.empty((len(a) + len(b) - n - m - 1, 2), np.int64)
    kinds = np.empty(len(ends), np.int64)
    atoms, links = 0, 1
    for half, raw in enumerate((a, b)):
        k = int(raw[0])
        seen = 0
        for i in range(k):
            code = raw[1 + i]
            if code & SITE:
                ends[0, half] = atoms + i
                code ^= SITE
                seen += 1
            labels[atoms + i] = code
        if seen != 1:
            raise ValueError("one root required")
        for j in range(k + 1, len(raw)):
            code = raw[j]
            ends[links, 0] = atoms + (code // 8) // k
            ends[links, 1] = atoms + (code // 8) % k
            kinds[links] = code % 8
            links += 1
        atoms += k
    kinds[0] = 1
    return certificate(labels, *csr_of(atoms, ends, kinds)).astype(np.uint32)


def identity(a, b):
    key = _join(np.frombuffer(a, np.uint32), np.frombuffer(b, np.uint32))
    require(len(key), "unsupported certificate")
    return key.tobytes()


@lru_cache(maxsize=256)
def exit_atom(link):
    """Opening the specified terminal carboxyl group leaves one under-valent carbonyl."""
    root, labels, ends, kinds = decode(link)
    valence = (labels >> 4) & 15
    carbonyls = set()
    for (a, b), kind in zip(ends, kinds, strict=True):
        valence[a] += kind
        valence[b] += kind
        if kind == 2:
            for i, j in ((a, b), (b, a)):
                if labels[i] & 15 == 0 and labels[j] & 15 == 3:
                    carbonyls.add(int(i))
    exits = [k for k in carbonyls if valence[k] == 3 and k != root]
    require(len(exits) == 1, "non-unique linker attachment")
    return exits[0]


def linked(a, b, linker):
    root, label, ends, kind = decode(linker)
    i, al, ae, ak = decode(a)
    j, bl, be, bk = decode(b)
    offset = len(al)
    after = offset + len(label)
    edges = np.vstack(
        (ae, ends + offset, be + after, [[i, root + offset], [exit_atom(linker) + offset, j + after]])
    )
    bonds = np.concatenate((ak, kind, bk, [1, 1]))
    nodes = np.concatenate((al, label, bl))
    key = certificate(nodes, *csr_of(len(nodes), edges, bonds))
    require(len(key), "invalid linked graph")
    return key.astype(np.uint32).tobytes()


def primitives(policy, links, actions):
    """Keep the frozen action ranks, including duplicate drawings' original positions."""
    entries = []
    for code in actions[:DEPTH]:
        if code < 0:
            break
        i, j, k = policy.parts(int(code))
        a, b = policy.left[i], policy.right[j]
        key = linked(a, b, links[k - 1]) if k else identity(a, b)
        entries.append(Drawing(key, int(code), policy.write(code)))
    return entries


def beam(scores, pairs, left, right, cache, depth=DEPTH):
    """Exact ordered distinct drawings with a partial sort and reusable route certificates."""
    result = {}
    for _, pair in _by_bound(scores, pairs, batch=2 * depth):
        if pair not in cache:
            i, j = divmod(pair, len(right))
            a, b = left[i], right[j]
            cache[pair] = Drawing(identity(a, b), pair, product(a, b))
        row = cache[pair]
        result.setdefault(row.key, row)
        if len(result) == depth:
            break
    return list(result.values())


def rings(scores, pairs, drawings, depth=32):
    """Same admissible bound and site order as the frozen ring search, plus proof codes."""
    heap, results = [], {}
    stream = iter(_by_bound(scores, pairs))
    cursor = next(stream, None)
    visits = 0
    while len(results) < depth and (heap or cursor is not None):
        if cursor is not None and (not heap or cursor <= heap[0][:2]):
            bound, pair = cursor
            i, j = divmod(pair, len(drawings))
            for x, y, penalty in secondary(drawings[i], drawings[j]):
                heapq.heappush(heap, (bound + penalty, pair, x, y))
            cursor = next(stream, None)
            visits += 1
        else:
            _, pair, x, y = heapq.heappop(heap)
            i, j = divmod(pair, len(drawings))
            raw = ring_identity(drawings[i], x, drawings[j], y)
            require(max(x, y) < 4096 and pair < 1 << 39, "ring ledger overflow")
            code = pair << 24 | x << 12 | y
            key = np.frombuffer(raw, np.uint32).copy()
            key[1] ^= SITE
            results.setdefault(raw, Drawing(key.tobytes(), code, spelling(raw)))
    return list(results.values()), visits


def weave(bridge, ring):
    """Keep the original 20+5 placements exactly, then append the deeper blocks."""
    rows = []
    for block in range(32):
        if block == 5:
            rows.extend([None] * (LIMIT - len(rows)))
        rows.extend(bridge[block * 4 : block * 4 + 4])
        rows.extend(ring[block : block + 1])
    return rows[:DEPTH]


def fuse(families, depth):
    require(1 <= depth <= DEPTH, "unregistered depth")
    points, representative = {}, {}
    for rows in families:
        seen = set()
        for rank, entry in enumerate(rows[:depth], 1):
            if entry is None or entry.key in seen:
                continue
            key = entry.key
            seen.add(key)
            points[key] = points.get(key, 0) + SCALE // rank
            choice = rank, entry.smiles
            if key not in representative or choice < representative[key]:
                representative[key] = choice

    def priority(key):
        raw = representative[key][1]
        return -points[key], hashlib.blake2b(raw.encode(), digest_size=8).digest(), raw

    return pad([representative[key][1] for key in heapq.nsmallest(LIMIT, points, key=priority)])


def mixed_routes(mix, centres, x, y, sim):
    ids = mass_matches(mix.mass, mix.order, mix.primitive, centres)
    donor = np.maximum.reduceat(sim[mix.owners], mix.off)
    internal = np.concatenate(
        [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in mix.policy.sites]
    )
    return affinity(
        ids,
        centres,
        x,
        y,
        mix.primitive,
        mix.mass,
        mix.atom,
        mix.observed,
        mix.direct,
        len(mix.policy.acid),
        internal,
        mix.penalty,
        donor,
        mix.prior,
        mix.oxygen,
    )


@njit(cache=True)
def boosted(scores, pairs, n, left, both):
    out = scores.copy()
    for k, code in enumerate(pairs):
        i, j = divmod(code, n)
        out[k] += left[i]
        if both:
            out[k] += left[j]
    return out


class Search:
    def __init__(self, table, additions, tables, profiles, reverse, weights):
        self.bank = Parts(table)
        self.mix = Mixed(tables, profiles, additions)
        self.links = tables[2]["drawing"].to_list()
        index = dict(zip(self.mix.drawing, range(len(self.mix.drawing)), strict=True))
        self.existing = np.array([index[part] for part in self.bank.drawings])
        self.reverse = reverse
        self.weights = weights

    def run(self, scans, sim, action):
        base, mix = self.bank, self.mix
        evidence = base.query(scans, sim)
        x, y = ion_axis(scans)
        bonus = sparse(*self.reverse, len(mix.mass), x, y)
        space = base.space(evidence, False)
        b = rescore(space, self.weights)
        edited = boosted(b, space.pairs, len(base.mass), bonus[self.existing], True)
        cache = {}
        old_b = beam(b, space.pairs, base.drawings, base.drawings, cache)
        new_b = beam(edited, space.pairs, base.drawings, base.drawings, cache)
        ring = base.space(evidence, True)
        r, visits = rings(rescore(ring, self.weights), ring.pairs, base.drawings)
        old_p, new_p = weave(old_b, r), weave(new_b, r)
        cache = {}
        m, ids = mixed_routes(mix, evidence[0], x, y, sim)
        old_m = beam(m, ids, mix.drawing, mix.primitives, cache)
        new_m = beam(
            boosted(m, ids, len(mix.primitive), bonus, False), ids, mix.drawing, mix.primitives, cache
        )
        pure = primitives(mix.policy, self.links, action)
        output = {
            "graph25": fuse([old_p, pure, old_m], LIMIT),
            "graph128": fuse([old_p, pure, old_m], DEPTH),
            "distal": fuse([new_p, pure, new_m], DEPTH),
        }
        for name, rows in zip(TEXT[:8], (old_p, old_b, r, old_m, pure, new_b, new_p, new_m), strict=True):
            output[name] = pad([entry.smiles if entry else None for entry in rows[:LIMIT]])
        for name, rows in zip(TRACES, (old_b, r, old_m, new_b, new_m), strict=True):
            output[name] = [entry.code for entry in rows]
        values = len(b), len(ring.pairs), len(m), visits, len(pure)
        output.update(dict(zip(COUNTS, values, strict=True)))
        return output
