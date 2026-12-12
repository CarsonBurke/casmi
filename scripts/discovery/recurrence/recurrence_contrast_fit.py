"""Fit a three-location likelihood using the blind precursor competitions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import recurrence_contrast as model
from scripts.discovery import (
    cleavage_fit,
    event_fit,
    recurrence_batch,
    route_training,
    scan_marks_fit,
)

ROOT = Path("data/tmp/discovery_recurrence_contrast_20261212")
MODULE = "scripts.discovery.recurrence_contrast_fit"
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
    inputs = dict(**base["upstream"], recurrence=recurrence_batch.PINS["fit"])
    cfg = event_fit.contract(
        TRIAL,
        inputs,
        model,
        scan_marks_fit,
        recurrence_batch,
        *recurrence_batch.DEPENDENCIES,
    )
    cfg["scan"] = base
    return cfg


def training_table(stats):
    table = scan_marks_fit.training_table(stats)
    recurrence_batch.attach(table, epochs=EPOCHS, batch=BATCH, stats=stats)
    table.proof["recurrence"] = recurrence_batch.PINS["fit"]
    return table


def features(table, ids, physical):
    return (*physical, table.neighbors[ids], table.scan_context[ids], table.recurrent.batch(ids))


def invalid(args):
    return args[0][0].overflow | args[3].batch.overflow | args[-1].overflow


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = features(table, rows.ids, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    loss = cleavage_fit.objective(table.prior[ids] + rows.restore(delta), target, active)
    return loss, invalid(args)


if __name__ == "__main__":
    route_training.main(TRIAL)
