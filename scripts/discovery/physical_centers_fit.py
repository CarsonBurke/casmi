"""Detached location regression and width-only response, full raw FIT."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import physical_centers as model
from scripts.discovery import cleavage_fit, event_fit, physical_targets, precision_path_fit, route_training

ROOT = Path("data/tmp/discovery_physical_centers_20261212")
MODULE = "scripts.discovery.physical_centers_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = precision_path_fit.BATCH, precision_path_fit.EPOCHS
METRICS = ("objective", "order_nll", "top1", "location", "supervised", "measurements", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader
training_table = precision_path_fit.training_table
DEPENDENCIES = (model, physical_targets, precision_path_fit, *precision_path_fit.DEPENDENCIES)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    return event_fit.contract(TRIAL, precision_path_fit.contract()["upstream"], *DEPENDENCIES)


def measure(net, arm, table, ids, cap, target, active):
    args, rows = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta, observation = net(
            *args, table.neighbors[rows.ids], table.scan_context[rows.ids], observed=True
        )
    order = cleavage_fit.objective(table.prior[ids] + rows.restore(delta), target, active)
    (aux, count, measured), bad = physical_targets.objective(
        table, rows, target, active, args[1], observation
    )
    loss = order[0] + aux if arm == "physical" else order[0]
    result = torch.stack((loss, order[0], order[1], aux, count, measured, order[2]))
    return result, bad | args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    route_training.main(TRIAL)
