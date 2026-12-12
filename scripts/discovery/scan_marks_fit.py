"""Use recurrent, missing and calibrated ion evidence in full FIT competitions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import scan_marks as model
from scripts.discovery import (
    cleavage_fit,
    cross_formula_fit,
    event_fit,
    path_scan_virtual,
    route_training,
)

ROOT = Path("data/tmp/discovery_scan_marks_20261212")
MODULE = "scripts.discovery.scan_marks_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = cross_formula_fit.BATCH, cross_formula_fit.EPOCHS
METRICS = ("order_nll", "top1", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    inputs = dict(**cross_formula_fit.contract()["upstream"], scan_context=path_scan_virtual.PIN)
    return event_fit.contract(
        TRIAL,
        inputs,
        model,
        cross_formula_fit,
        *cross_formula_fit.DEPENDENCIES,
        path_scan_virtual,
        *path_scan_virtual.DEPENDENCIES,
    )


def training_table(stats):
    table = cross_formula_fit.training_table(stats)
    path_scan_virtual.attach(table, stats=stats)
    table.proof = dict(table.proof, scan_context=path_scan_virtual.PIN)
    return table


def measure(net, arm, table, ids, cap, target, active):
    args, rows = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args, table.neighbors[rows.ids], table.scan_context[rows.ids])
    loss = cleavage_fit.objective(table.prior[ids] + rows.restore(delta), target, active)
    return loss, args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    route_training.main(TRIAL)
