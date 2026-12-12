"""Exact six-step graph input on the new cross-formula carrier schedule.

FIT training:
    activate(table, epochs=4, batch=128)
    args, rows = table.batch(ids, cap)
    graph = context(table, rows, args)
    # use table.neighbors[rows.ids] and rows.restore(scores)
Existing supplied trajectory_site_fit.Table or raw trajectory_site_issue.EventTable:
    args = table.batch(ids, cap)
    graph = context(table, ids, args)

Both callers must include graph.error in their overflow guard.
"""

from __future__ import annotations

import torch

from casmi.inverse import trajectory_site, trajectory_site_pack, yield_reader
from scripts.discovery import (
    cleavage_fit,
    cross_formula_fit,
    fit_routes_table,
    path_archive,
    trajectory_site_fit,
)
from scripts.discovery import trajectory_site_transfer_build as build
from scripts.discovery import trajectory_site_transfer_store as store
from scripts.discovery.refit_model_data import require

PIN = "03afd73853cd675ec4a95e06a19e7e51769f5dd74611e8827e97cc519ca8887d"
DEPENDENCIES = (
    build,
    store,
    trajectory_site_fit,
    trajectory_site_pack,
    trajectory_site,
    cross_formula_fit,
    fit_routes_table,
    yield_reader,
)


def activate(table, *, epochs=4, batch=128):
    require(
        table.proof["paths"] == cross_formula_fit.PATHS
        and table.proof["menu"] == cross_formula_fit.MENU
        and table.proof["role"] == "fit"
        and table.proof["n"] == 70902,
        "wrong routed chemistry support",
    )
    doc = path_archive._receipt(build.ROOT, PIN, build.binding())
    require(
        doc["n"] + 1 == len(table.store.raw_off)
        and doc["k1"] == len(table.store.cuts)
        and doc["k2"] == len(table.extra.ring),
        "changed native bond dimensions",
    )
    order, _, cap = cleavage_fit.schedule(table.cost, epochs, batch)
    require(cap == table.sentinel, "changed physical schedule")
    draws = store.virtual_draws(table.router, table.store.index)
    layout = store.assemble(build.ROOT, doc, draws.device)
    table.context = trajectory_site_pack.Store(*layout, table.store.raw_off, table.extra.raw, draws, order)
    if not hasattr(table, "neighbors"):
        table.neighbors = yield_reader.cache(table.peaks)
    table.proof = dict(table.proof, chemistry=PIN)
    return table


def context(table, rows, args):
    ids = rows.ids if isinstance(rows, fit_routes_table.Rows) else rows
    if not isinstance(ids, torch.Tensor):
        raise ValueError("expected virtual rows or physical owner tensor")
    return table.context.batch(table.store.index[ids], table.cap[0], table.cap[2], args[3].batch)
