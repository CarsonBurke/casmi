"""Joint activation on the signed cross-formula, entire-drawing geometry."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import cooperative_cleavage as model
from scripts.discovery import (
    cleavage_fit,
    conditional_cleavage_fit,
    event_fit,
    route_training,
)
from scripts.discovery import trajectory_site_transfer as geometry

ROOT = Path("data/tmp/discovery_cooperative_cleavage_20261212")
MODULE = "scripts.discovery.cooperative_cleavage_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = conditional_cleavage_fit.BATCH, conditional_cleavage_fit.EPOCHS
METRICS = conditional_cleavage_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    base = conditional_cleavage_fit.contract()
    inputs = dict(**base["upstream"], chemistry=geometry.PIN)
    cfg = event_fit.contract(TRIAL, inputs, model, conditional_cleavage_fit, geometry, *geometry.DEPENDENCIES)
    cfg["ion"] = base
    return cfg


def training_table(stats):
    table = conditional_cleavage_fit.training_table(stats)
    return geometry.activate(table, epochs=EPOCHS, batch=BATCH)


def features(table, rows, physical):
    ids = rows.ids if isinstance(rows, geometry.fit_routes_table.Rows) else rows
    return (*conditional_cleavage_fit.features(table, ids, physical), geometry.context(table, rows, physical))


def invalid(args):
    return args[0][0].overflow | args[3].batch.overflow | args[-1].error


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    loss = cleavage_fit.objective(table.prior[ids] + rows.restore(delta), target, active)
    return loss, invalid(args)


if __name__ == "__main__":
    route_training.main(TRIAL)
