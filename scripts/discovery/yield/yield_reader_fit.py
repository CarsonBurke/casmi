"""Identify the common foreground fraction of an acquisition on real out-of-fold ranks."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import path_fast, path_fused, path_kernels, path_ops
from casmi.inverse import yield_reader as model
from scripts.discovery import cleavage_fit, event_fit, path_reader_fit

ROOT = Path("data/tmp/discovery_yield_reader_20261212")
MODULE = "scripts.discovery.yield_reader_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = path_reader_fit.BATCH, path_reader_fit.EPOCHS
METRICS = path_reader_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
binding = path_reader_fit.binding


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    cfg = event_fit.contract(
        TRIAL, binding("fit"), model, path_fast, path_fused, path_kernels, path_ops, path_reader_fit
    )
    cfg["physical"] = path_reader_fit.contract()
    return cfg


class Table(path_reader_fit.Table):
    def __init__(self, role):
        super().__init__(role)
        self.neighbors = model.cache(self.peaks)


def measure(net, arm, table, ids, cap, target, active):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        increments = net(*args, table.neighbors[ids] if net.repeat is not None else None)
    sums = cleavage_fit.objective(table.prior[ids] + increments, target, active)
    return sums, args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
