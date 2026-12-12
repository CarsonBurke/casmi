"""Fit one response shared by the direct products and observed internal loss process."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import conditional_cleavage as model
from casmi.inverse import internal_loss
from scripts.discovery import (
    cleavage_fit,
    event_fit,
    path_ladder_virtual,
    route_training,
    scan_marks_fit,
)

ROOT = Path("data/tmp/discovery_conditional_cleavage_20261212")
MODULE = "scripts.discovery.conditional_cleavage_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = scan_marks_fit.BATCH, scan_marks_fit.EPOCHS
METRICS = scan_marks_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    base = scan_marks_fit.contract()
    inputs = dict(**base["upstream"], moments=path_ladder_virtual.PIN, primary=path_ladder_virtual.PRIMARY)
    cfg = event_fit.contract(
        TRIAL,
        inputs,
        model,
        internal_loss,
        scan_marks_fit,
        path_ladder_virtual,
        *path_ladder_virtual.DEPENDENCIES,
    )
    cfg["scan"] = base
    return cfg


def extend(table, role="fit", virtual=None):
    path_ladder_virtual.attach(table, role, virtual)
    table.exposure = internal_loss.cache(table.peaks)
    if virtual is None:
        table.proof = dict(table.proof, moments=path_ladder_virtual.PIN, primary=path_ladder_virtual.PRIMARY)
    return table


def training_table(stats):
    return extend(scan_marks_fit.training_table(stats))


def features(table, ids, physical):
    b = physical[0][0]
    return (
        *physical,
        table.neighbors[ids],
        table.scan_context[ids],
        table.ladder(ids, b),
        table.exposure[ids],
        table.primary(ids, b),
    )


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    inputs = features(table, rows.ids, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*inputs)
    loss = cleavage_fit.objective(table.prior[ids] + rows.restore(delta), target, active)
    return loss, physical[0][0].overflow | physical[3].batch.overflow


if __name__ == "__main__":
    route_training.main(TRIAL)
