"""Join disjoint rooted fragments and enumerate legal bridge edits once per physical formula."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import local
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi.inverse import analog_memory_portable_search as search
from casmi.inverse import completion, completion_branch_features, completion_rewire
from casmi.structure import certify, pickled
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery.observed_bundle import require


@njit(cache=True, nogil=True)
def direct(code, off, routes, width):
    exact = np.zeros((len(routes), width), np.int32)
    for i, route in enumerate(routes):
        a, b = route // search.BASE, route % search.BASE
        labels, edges, order = bits.stitch(code[off[a] : off[a + 1]], code[off[b] : off[b + 1]])
        key = certify.certificate(labels & (completion.RING - 1), *certify.csr_of(len(labels), edges, order))
        if not len(key):
            # LEAVES refusal consumes the action but supplies no comparable identity.
            continue
        if len(key) >= width:
            raise ValueError("unsupported product certificate")
        exact[i, : len(key)] = key
        exact[i, -1] = len(key)
    return exact


@njit(cache=True, nogil=True)
def encode(code, off, routes, slots, result):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    for i, route in enumerate(routes):
        a, b = route // search.BASE, route % search.BASE
        graph = bits.stitch(code[off[a] : off[a + 1]], code[off[b] : off[b + 1]])
        completion_branch_features.encode(*graph, result[slots[i]], counts, touched)


@njit(cache=True, nogil=True)
def changed(labels, edges, orders, moves, slots, result):
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    for i, (j, side, old, dest) in enumerate(moves):
        if edges[j, side] != old:
            raise ValueError("stale editing action")
        labels[old] += completion.H
        labels[dest] -= completion.H
        edges[j, side] = dest
        completion_branch_features.encode(labels, edges, orders, result[slots[i]], counts, touched)
        edges[j, side] = old
        labels[old] -= completion.H
        labels[dest] += completion.H


@njit(cache=True, nogil=True)
def flatten(exact):
    lengths = exact[:, -1].copy()
    raw = np.empty(lengths.sum(), np.int32)
    digest = np.empty(len(lengths), np.uint64)
    k = 0
    for i, n in enumerate(lengths):
        raw[k : k + n] = exact[i, :n]
        digest[i] = certify.digest(exact[i, :n])
        k += n
    return lengths, raw, digest


def prefixes(executor, lex, plan, values, start, stop):
    scratch = local()
    cuts = np.searchsorted(plan.owner, np.arange(start, stop + 1))

    def select(i):
        first, last = cuts[i - start : i - start + 2]
        if first == last:
            return []
        if not hasattr(scratch, "values"):
            scratch.values = np.empty(len(lex.source), np.float32)
        sl = slice(*plan.ptr[i : i + 2])
        scratch.values[plan.addresses[sl]] = values[sl]
        rows = []
        for j in range(first, last):
            g = plan.request[j]
            options = plan.matches[slice(*plan.start[g : g + 2])]
            rows.append(search.prefix(lex, options, scratch.values, plan.budget[j]))
        return rows

    return [item for owner in executor.map(select, range(start, stop)) for item in owner]


def parents(inventory, seed):
    sid = np.unique(seed[seed >= 0])
    if not len(sid):
        return {}
    require(not np.isin(sid, inventory.banned).any(), "excluded seed")
    c = inventory.graph(sid)
    require(not c["status"].any(), "invalid starting drawing")
    result = {}
    for i, row in enumerate(sid):
        a = slice(*c["atom_off"][i : i + 2])
        b = slice(*c["bond_off"][i : i + 2])
        result[row] = edits.inputs((c["atom"][a], c["bond"][b], c["bond_feat"][b]))
    return result


def combine(lex, seed, parents, choices, ids):
    """One dictionary per composition. Pool execution only after censoring private routes."""
    pool = np.unique(np.concatenate([choices[j][0] for j in ids]))
    width = max(
        [
            2 * lex.width + 1,
            *(len(parents[s][0]) + len(parents[s][1]) + 2 for s in np.unique(seed[ids]) if s >= 0),
        ]
    )
    blocks = [direct(lex.code, lex.off, pool, width)]
    mutations = {}
    position = len(pool)
    for sid in np.unique(seed[ids]):
        if sid < 0:
            continue
        graph = parents[sid]
        codes, actions = edits.candidates(*graph, width)
        span = slice(position, position + len(codes))
        mutations[sid] = span, graph, actions
        blocks.append(codes)
        position = span.stop
    union = np.concatenate(blocks)
    # Filter failed certificates before deduplication. Never let empty keys
    # collapse into a proposal, acquire a price, or borrow a different route.
    supported = union[:, -1] > 0
    if supported.all():
        take, back = bits.unique(union)
    else:
        live = np.flatnonzero(supported)
        keep, accepted = bits.unique(union[live])
        take = live[keep]
        back = np.full(len(union), -1, np.int64)
        back[live] = accepted
    exact = union[take]
    packed = np.zeros((len(take), bits.WIDTH), np.uint8)
    rows = np.flatnonzero(take < len(pool))
    if len(rows):
        encode(lex.code, lex.off, pool[take[rows]], rows, packed)
    for span, graph, action in mutations.values():
        rows = np.flatnonzero((take >= span.start) & (take < span.stop))
        if len(rows):
            changed(*graph, action[take[rows] - span.start], rows, packed)
    output = {}
    for j in ids:
        routes, prob, _ = choices[j]
        left = back[np.searchsorted(pool, routes)]
        if len(left) and left.min() < 0:
            valid = left >= 0
            left, prob = left[valid], prob[valid]
        revised = [np.unique(back[mutations[s][0]]) for s in seed[j] if s >= 0]
        revised = [v for v in revised if len(v)]
        symbols = np.unique(np.concatenate([left, *revised]))
        mass = np.zeros((len(symbols), 6), np.float64)
        if len(left):
            loc = np.searchsorted(symbols, left)
            np.maximum.at(mass[:, 0], loc, prob)
            np.add.at(mass[:, 1], loc, prob)
            np.add.at(mass[:, 2], loc, 1)
        for v in revised:
            loc = np.searchsorted(symbols, v)
            value = 1 / (len(revised) * len(v))
            mass[loc, 3] = np.maximum(mass[loc, 3], value)
            mass[loc, 4] += value
            mass[loc, 5] += 1
        output[j] = symbols, mass
    return output, packed, completion_rewire.scores(exact, lex.tables)[:, 0].copy(), flatten(exact)


def bounded(executor, fn, groups, workers):
    pending = deque()
    for group in groups:
        pending.append(executor.submit(fn, group))
        if len(pending) >= workers * 3:
            yield pending.popleft().result()
    for item in pending:
        yield item.result()


def build(lex, req, plan, prices, inventory, workers, store, *, start=0, proof=None):
    """The caller can consume each packed block immediately or stage it for a GPU-only lease."""
    stop = start + len(req.ptr) - 1
    sl = slice(*np.searchsorted(plan.owner, [start, stop]))
    require(
        np.array_equal(plan.owner[sl] - start, req.owner)
        and np.array_equal(plan.budget[sl], req.budget)
        and np.array_equal(plan.group[sl], req.group),
        "incompatible composition axes",
    )
    order = np.argsort(req.group, kind="stable")
    _, first = np.unique(req.group[order], return_index=True)
    groups = np.split(order, first[1:]) if len(order) else []
    private = [None] * len(req.group)
    lengths, raw, digest, splice = [], [], [], []
    position = 0
    with ThreadPoolExecutor(workers) as pool:
        parent = pool.submit(parents, inventory, req.seed)
        choices = prefixes(pool, lex, plan, prices, start, stop)
        native = parent.result()
        if proof is not None:
            proof(lex, req, plan, prices, start, native, choices)

        def work(ids):
            return combine(lex, req.seed, native, choices, ids)

        for result, packed, geo, (sizes, code, keys) in bounded(pool, work, groups, workers):
            for j, (idx, mass) in result.items():
                private[j] = (idx + position, mass)
            if len(packed):
                store(packed, result)
                lengths.append(sizes)
                raw.append(code)
                digest.append(keys)
                splice.append(geo)
                position += len(packed)

    def cat(columns, dtype):
        return np.concatenate(columns) if columns else np.empty(0, dtype)

    words = cat(raw, np.int32)
    ptr = np.r_[0, cat(lengths, np.int32).cumsum(dtype=np.int64)]
    listed = inventory.listed(cat(digest, np.uint64), words, ptr)
    slots = cat([x for x, _ in private], np.int64)
    return SimpleNamespace(
        raw=words,
        off=ptr,
        slots=slots,
        duplicate=listed,
        mass=np.concatenate([m for _, m in private]) if private else np.empty((0, 6)),
        splice=cat(splice, np.float32),
        cut=np.r_[0, np.cumsum([len(x) for x, _ in private], dtype=np.int64)],
    )
