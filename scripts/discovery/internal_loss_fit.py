"""Train a shared likelihood of chemical routes and measured internal transitions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import internal_loss as model
from casmi.inverse import path_primary
from scripts.discovery import cleavage_fit, event_fit, yield_reader_fit
from scripts.discovery import path_ladder_table as physical

ROOT = Path("data/tmp/discovery_internal_loss_20261212")
MODULE = "scripts.discovery.internal_loss_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = yield_reader_fit.BATCH, yield_reader_fit.EPOCHS
METRICS = yield_reader_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
binding = physical.binding


class Table(physical.Table):
    def __init__(self, role):
        super().__init__(role)
        self.exposure = model.cache(self.peaks)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    cfg = event_fit.contract(
        TRIAL, binding("fit"), model, path_primary, yield_reader_fit, physical, *physical.DEPENDENCIES
    )
    cfg["physical"] = yield_reader_fit.contract()
    return cfg


def prepare(table, ids, cap):
    args = table.batch(ids, cap)
    b, k = args[0][0], args[3].batch
    counts = table.counts.batch(table.store.index[ids].contiguous(), b, k)
    features = table.ladder(ids, b)
    return (
        *args,
        table.neighbors[ids],
        features,
        table.exposure[ids],
        counts.primary,
    ), b.overflow | k.overflow


def measure(net, arm, table, ids, cap, target, active):
    args, overflow = prepare(table, ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        increments = net(*args)
    prior = table.joint if arm == "public" else table.prior
    return cleavage_fit.objective(prior[ids] + increments, target, active), overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
