"""Measure scheduled recurrent widths from authenticated row offsets only."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    cleavage_fit,
    fit_routes_bridge,
    fit_routes_table,
    fit_routes_two,
    observed_physical_resolve,
    observed_two_channel,
    path_reader_fit,
    recurrence_batch,
)
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def offsets(role):
    if role != "fit":
        bridge = observed_physical_resolve.load(role)["products"]
        second = observed_two_channel.load(role, "products", bridge=bridge)
        return bridge, second
    doc, cols = fit_routes_two.manifest(rr.source.inputs.PATHS)
    first, spec = fit_routes_bridge._manifest(doc["binding"]["bridge"])
    fields = ("index", "owner", "cut_off", "hit_off")
    a, _ = fit_routes_bridge._read(first, {k: spec[k] for k in fields}, {"bridge", "virtual"})
    b = {c.path.name: c.read()[0] for c in cols if c.path.name in {"off", "ring_off"}}
    require(data.sha(a["index"]) == doc["index"], "changed signed physical slots")
    return SimpleNamespace(**a), SimpleNamespace(**b)


def expanded(raw, mark, index, pad):
    length = np.diff(raw)
    off = np.empty(index.size + 1 + pad, np.int32)
    off[0] = 0
    off[1 : index.size + 1] = length[index.ravel()]
    off[index.size + 1 :] = 0
    off.cumsum(dtype=np.int32, out=off)
    cost = np.stack((np.diff(off[: index.size + 1 : 128]), np.diff(mark[::128])), axis=1).astype(np.int64)
    return off, cost


def physical(role):
    bridge, two = offsets(role)
    epochs = 4 if role == "fit" else 1
    pad = rr.K if role == "fit" else 0
    c_off, a = expanded(bridge.cut_off, bridge.hit_off, bridge.index, pad)
    r_off, b = expanded(two.ring_off, two.off, bridge.index, pad)
    if role == "fit":
        starts = np.flatnonzero(np.r_[True, np.diff(bridge.owner) > 0]).astype(np.int32)
        lengths = np.diff(np.r_[starts, np.int32(len(bridge.owner))])
        cost, sentinel, cap, width = fit_routes_table.budget(a, b, starts, lengths, epochs, 128)
    else:
        cost, sentinel, cap = path_reader_fit.budget(a, b, epochs)
        width = 128
    ids, valid, check = cleavage_fit.schedule(cost, epochs, 128)
    require(check == sentinel, "crossed schedule")
    return SimpleNamespace(
        cap=cap,
        ids=ids,
        valid=valid,
        sentinel=sentinel,
        width=width,
        c_off=c_off,
        r_off=r_off,
        cost=cost,
        owner=bridge.owner,
        epochs=epochs,
    )


def profile(role):
    plan = physical(role)
    doc, columns = rr.columns(role, recurrence_batch.segments.PINS[role])
    off = next(c.read()[0] for c in columns if c.path.name == "off")
    require(data.sha(plan.owner) == doc["origin"]["virtual"], "changed expanded placement")
    _, columns = recurrence_batch.columns(role)
    span = next(c.read()[0] for c in columns if c.path.name == "span")
    est = recurrence_batch.budget(plan.cost, plan.ids, plan.owner, off, span, physical=role == "fit")
    print(role, plan.cap, plan.width, est.describe(), usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("fit", "history", "prospective"))
    with usage.Scope() as scope:
        for role in parser.parse_args().roles:
            profile(role)
    print(scope.report(), flush=True)
