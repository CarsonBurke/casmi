"""Real acquisition inputs shared by all conditional formation treatments."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import acquisition_hazard as model
from casmi.inverse import path_primary, yield_reader
from scripts.discovery import cleavage_fit, event_fit, path_archive, path_device, yield_reader_fit

ROOT = Path("data/tmp/discovery_acquisition_hazard_20261212")
MODULE = "scripts.discovery.acquisition_hazard_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = yield_reader_fit.BATCH, yield_reader_fit.EPOCHS
METRICS = yield_reader_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
binding = yield_reader_fit.binding


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    cfg = event_fit.contract(
        TRIAL, binding("fit"), model, path_primary, path_device, path_archive, yield_reader_fit
    )
    cfg["physical"] = yield_reader_fit.contract()
    return cfg


class Table(path_device.Table):
    def __init__(self, role):
        super().__init__(role)
        self.neighbors = yield_reader.cache(self.peaks)
        self.context = model.cache(self.peaks)
        self.joint = path_device._upload(self.offsets.joint)


def prepare(table, ids, cap):
    args = table.batch(ids, cap)
    return (*args, table.neighbors[ids], table.context[ids]), args[0][0].overflow | args[3].batch.overflow


def measure(net, arm, table, ids, cap, target, active):
    args, overflow = prepare(table, ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = net(*args)
    prior = table.joint if arm == "public" else table.prior
    return cleavage_fit.objective(prior[ids] + values, target, active), overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
