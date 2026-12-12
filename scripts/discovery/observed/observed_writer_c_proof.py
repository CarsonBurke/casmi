"""Parity against the independent raw issue at matched 40125 cap logits."""

import numpy as np

from scripts.discovery import observed_writer_c_graph as graph
from scripts.discovery import rel_completion_raw_issue as original
from scripts.discovery.observed_bundle import require


def verify(lex, req, plan, prices, start, native, choices):
    cases = np.unique(
        np.r_[np.linspace(0, len(req.group) - 1, 120, dtype=int), np.argsort([c[2] for c in choices])[-8:]]
    )
    scratch = np.full(len(lex.source), np.nan, np.float32)
    total = 0
    offset = np.searchsorted(plan.owner, start)
    for j in cases:
        owner = req.owner[j] + start
        sl = slice(*plan.ptr[owner : owner + 2])
        scratch[plan.addresses[sl]] = prices[sl]
        k = plan.request[offset + j]
        pairs = plan.matches[slice(*plan.start[k : k + 2])].astype(np.int64)
        expected = original.private(
            (pairs, lex.ptr, lex.order, lex.source, lex.freq), scratch, req.budget[j], lex.n_sources
        )
        require(
            all(np.array_equal(a, b) for a, b in zip(choices[j], expected, strict=True)),
            "unmatched private law",
        )
        total += len(expected[0])
        scratch[plan.addresses[sl]] = np.nan
    print("verified choices", len(cases), total, flush=True)
    keys = np.zeros((len(lex.source), lex.width), np.int32)
    size = np.diff(lex.off)
    checked = 0
    for j in np.flatnonzero((req.seed >= 0).any(1))[::57]:
        routes = np.unique(choices[j][0])
        left, right = np.divmod(routes, graph.search.BASE)
        for k in np.unique(np.r_[left, right]):
            keys[k, : size[k]] = lex.code[lex.off[k] : lex.off[k + 1]]
        legacy = original.graphs.search.certify(keys, size, left.astype(np.int32), right.astype(np.int32))
        fresh = graph.direct(lex.code, lex.off, routes, 2 * lex.width + 1)
        require(np.array_equal(legacy, fresh), "different join certificate")
        expected = original.graphs.pack.encode(keys, size, left.astype(np.int32), right.astype(np.int32))
        actual = np.zeros_like(expected)
        graph.encode(lex.code, lex.off, routes, np.arange(len(routes)), actual)
        require(np.array_equal(actual, expected), "different join features")
        checked += len(routes)
        for sid in req.seed[j]:
            if sid < 0:
                continue
            data = native[sid]
            _, moves = original.edits.candidates(*data, 2 * lex.width + 1)
            expected = original.edits.encode(*data, moves)
            actual = np.zeros_like(expected)
            graph.changed(*data, moves, np.arange(len(moves)), actual)
            require(np.array_equal(actual, expected), "different edit features")
            checked += len(moves)
    print("verified fingerprints", checked, flush=True)
