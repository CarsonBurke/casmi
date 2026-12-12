"""Aggregate measured routes into an exact, compact fragment-address plan."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from casmi.inverse import analog_memory_portable_search as search
from casmi.inverse import completion_raw
from scripts.discovery import analog_memory_portable_bank as bank
from scripts.discovery.observed_bundle import require


def plan(lex, grid, inputs):
    ns = [len(x.ids) for x in inputs]
    begin = np.r_[0, np.cumsum(ns, dtype=np.int64)]
    cuts = [completion_raw.select(x.routes) for x in inputs]
    owner = np.concatenate([x.owner + offset for x, offset in zip(cuts, begin[:-1], strict=True)])
    route, group, budget = (
        np.concatenate([getattr(x, k) for x in cuts]) for k in ("route", "group", "budget")
    )
    groups, request = np.unique(group, return_inverse=True)
    request = request.ravel().astype(np.int32)
    start, matches = search.pairs(lex.formula, grid.formula[groups].astype(np.int32))
    ptr, addresses = search.active(begin[-1], owner, request, start, matches, lex.ptr, lex.order)
    return SimpleNamespace(
        begin=begin,
        owner=owner,
        route=route,
        group=group,
        groups=groups,
        request=request,
        budget=budget,
        start=start,
        matches=matches,
        ptr=ptr,
        addresses=addresses,
    )


def project(root, pin, requests, scorer):
    """Decode each tile once, retaining only fragment logits used by at least one requested join."""
    import torch

    with torch.inference_mode():
        q = scorer.query
        require(len(q) + 1 == len(requests.ptr), "unknown raw queries")
        values = np.empty(len(requests.addresses), np.float32)
        cursors = requests.ptr[:-1].copy()
        start = 0
        for block in bank.bits(root, pin):
            y = scorer.embed(torch.as_tensor(block, device=q.device))
            z = (q @ y.T).cpu().numpy()
            search.collect(values, cursors, requests.ptr, requests.addresses, z, start)
            start += len(block)
            del y, z
        require(np.array_equal(cursors, requests.ptr[1:]) and np.isfinite(values).all(), "missing price")
        return values
