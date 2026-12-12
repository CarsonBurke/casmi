"""Train the shared directed-site update on all sealed FIT menus."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import path_primary, trajectory_site_inputs, trajectory_site_pack, yield_reader
from casmi.inverse import trajectory_site as model
from scripts.discovery import (
    cleavage_fit,
    event_fit,
    path_archive,
    path_device,
    trajectory_site_archive,
    yield_reader_fit,
)
from scripts.discovery.refit_model_data import require

ROOT = trajectory_site_archive.ROOT / "reader"
MODULE = "scripts.discovery.trajectory_site_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = yield_reader_fit.BATCH, yield_reader_fit.EPOCHS
METRICS = yield_reader_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
PINS = dict(
    fit="135552b927cedfb21090049282cfd2ece61aed7c7dea744b1132ecc3d25bbced",
    receiver="b0996f750be78567574a083a952d9032d91c94ce874d9165e4738ac6fb9fb2ae",
    historical="4d19f2654c694c147bd53b0f8c9c3aded9958b5b5d5ae75d460ca45068f02ae0",
    history="49bb7a7381977e11738d5e2930800515bcfb7d21769dd1d7751cba3e5b25d96d",
    prospective="be8029a1f5ecb7ca6b732643e909c61ab52e3fafa46ec3c2c700174314d10542",
)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def binding(role):
    return dict(**yield_reader_fit.binding(role), chemistry=PINS[role])


def contract():
    conf = event_fit.contract(
        TRIAL,
        binding("fit"),
        model,
        path_primary,
        path_device,
        path_archive,
        trajectory_site_inputs,
        trajectory_site_pack,
        trajectory_site_archive,
        yield_reader_fit,
    )
    conf["physical"] = yield_reader_fit.contract()
    return conf


def _stage(col):
    return path_device._Bytes(col.size, torch.device("cuda", torch.cuda.current_device()))


def load_layout(role):
    """Authenticate exactly the bytes put on the GPU before using addresses."""
    arc = trajectory_site_archive
    doc = arc.inspect(role, PINS[role])
    payload = {}
    for col in arc._columns(arc.ROOT / role, doc):
        _, storage, _ = col.read(_stage)
        require(storage.cursor == col.size, "incomplete upload")
        payload[col.path.name] = storage.data
    return doc, payload


def activate(table, role, *, sid=None):
    doc, arrays = load_layout(role)
    require(
        doc["n"] + 1 == len(table.store.raw_off)
        and doc["k1"] == len(table.store.cuts)
        and doc["k2"] == len(table.extra.ring)
        and (sid is None or sid == doc["sid"]),
        "wrong ordered physical incidence",
    )
    order, _, cap = cleavage_fit.schedule(table.cost, EPOCHS if role == "fit" else 1, BATCH)
    require(cap == table.sentinel, "unmatched graph schedule")
    table.neighbors = yield_reader.cache(table.peaks)
    table.context = trajectory_site_pack.Store(
        arrays["index"].view(torch.int32).view(-1, 3),
        arrays["words"].view(torch.int64),
        arrays["span"].view(torch.int16),
        doc["degree"],
        table.store.raw_off,
        table.extra.raw,
        table.store.index,
        order,
    )


def batch(table, ids, cap):
    physical = table.batch(ids, cap)
    graph = table.context.batch(table.store.index[ids], table.cap[0], table.cap[2], physical[3].batch)
    return (*physical, table.neighbors[ids], graph)


def invalid(args):
    return args[0][0].overflow | args[3].batch.overflow | args[-1].error


class Table(path_device.Table):
    def __init__(self, role):
        super().__init__(role)
        activate(self, role)
        self.proof["chemistry"] = PINS[role]


def measure(net, arm, table, ids, cap, target, active):
    args = batch(table, ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        increment = net(*args)
    sums = cleavage_fit.objective(table.prior[ids] + increment, target, active)
    return sums, invalid(args)


if __name__ == "__main__":
    event_fit.main(TRIAL)
