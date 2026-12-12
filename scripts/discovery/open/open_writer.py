"""Opt-in V5 decoding with independent native and additional proposal lists.

An authenticated LiveWriter is required. No proposal blending, release assets
or answer metadata. The caller owns ranking and any final submission cap.
"""

from __future__ import annotations

from heapq import merge
from operator import itemgetter
from typing import NamedTuple

import numpy as np
import torch

from casmi.chem import ELEMENT_INDEX, formula_vector, parse_formula
from casmi.denovo.tokens import HEAVY
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.v33 import live_writer as live
from scripts.discovery.open_formula_score import Menu, plans
from scripts.discovery.open_formulas import FormulaIndex

_HEAVY = [ELEMENT_INDEX[e] for e in HEAVY]


class Issue(NamedTuple):
    menu: Menu
    draws: tuple[int, ...]
    skipped: tuple[str | None, ...]
    native: tuple[live.Proposal, ...]
    extra: tuple[live.Proposal, ...]


def _accepted(vocab, formula, block, floor):
    ids, scores, done = block
    good = np.flatnonzero(done & np.isfinite(scores) & (scores > floor))
    visited = set()
    for j in good[np.argsort(-scores[good], kind="stable")]:
        spelling = ids[j].tobytes()
        if spelling in visited:
            continue
        visited.add(spelling)
        p = live._describe(vocab.decode(ids[j]))
        if p and np.array_equal(formula_vector(parse_formula(p.formula)), formula):
            yield scores[j], p


def _resolve_extra(vocab, blocks, native):
    # Retain only the best 16 unique proposals and one draw block. A tie
    # always favors an earlier route, then the earlier draw in that route.
    blocked = {p.key for p in native}
    ranked = []
    for formula, block in blocks:
        floor = ranked[-1][0] if len(ranked) == live._LIMIT else -np.inf
        offers = _accepted(vocab, formula, block, floor)
        kept = {}
        for score, p in merge(ranked, offers, reverse=True, key=itemgetter(0)):
            if p.key not in blocked:
                kept.setdefault(p.key, (score, p))
                if len(kept) == live._LIMIT:
                    break
        ranked = list(kept.values())
    return tuple(p for _, p in ranked)


def _skip(formula, supported, length):
    heavy = formula[_HEAVY]
    if np.any(heavy[~supported]):
        return "unsupported element"
    if heavy.sum() > length - 2:
        return "sequence length"
    return None


def _sample(writer, heavy, route, count):
    ws = writer.workspace
    ws.rng.manual_seed(173 + route)
    rounds = count // live._WIDTH
    if writer.device.type == "cpu":
        return live._sample_cpu(ws, heavy, rounds)
    ids, scores, _, done = ws.sample_rounds(heavy, rounds)
    return ids.numpy(), scores.numpy(), done.numpy()


def _issue(writer, source, donors, menu, budgets, supported, dtype):
    n = menu.n_native
    if not n:
        return Issue(menu, (), (), (), ())
    routes = menu.routes
    skipped = (None,) * n + tuple(_skip(f, supported, writer.cfg.max_len) for f in routes[n:])
    requested = live._DRAWS + budgets[: len(routes) - n]
    draws = tuple(0 if reason else count for reason, count in zip(skipped, requested, strict=True))

    def blocks():
        previous = None
        for route, (formula, count) in enumerate(zip(routes, draws, strict=True)):
            if not count:
                continue
            # Only the final native formula can occupy multiple slots.
            if previous is None or not np.array_equal(previous, formula):
                with cuda_autocast(writer.device, dtype):
                    heavy = writer._condition(source, donors, formula.copy())
                previous = formula
            yield formula, _sample(writer, heavy, route, count)

    stream = blocks()
    native = live._resolve(writer.vocab, [next(stream)[1] for _ in range(n)], routes[:n])
    extra = _resolve_extra(writer.vocab, stream, native)
    return Issue(menu, draws, skipped, native, extra)


def stream(
    writer: live.LiveWriter,
    rows,
    index: FormulaIndex | None = None,
    *,
    draws=(),
    score_batch=128,
    bounded=False,
):
    """Yield (id, Issue) for raw grouped rows. Each list is capped separately at 16.

    For example, draws=(128, 64) requests up to two extra formulas with those
    additional trajectory budgets. Unfilled slots consume nothing. A selected
    unwriteable slot has zero realized draws and its reason in Issue.skipped.
    """
    if not isinstance(draws, (tuple, list)) or any(
        type(n) is not int or n <= 0 or n % live._WIDTH for n in draws
    ):
        raise ValueError(f"extra draws must be positive integer multiples of {live._WIDTH}")
    if writer.workspace is not None:
        raise ValueError("writer already has an active stream")
    budgets = tuple(draws)
    supported = writer.vocab.atoms().any(axis=0) if budgets else None
    dtype = inference_autocast_dtype(writer.device, fp32=writer.device.type == "cpu")
    try:
        for uid, source, donors, menu in plans(
            writer, rows, index, extra=len(budgets), score_batch=score_batch, bounded=bounded
        ):
            with torch.inference_mode():
                issue = _issue(writer, source, donors, menu, budgets, supported, dtype)
            yield uid, issue
    finally:
        if writer.workspace is not None:
            writer.workspace.close()
            writer.workspace = None
