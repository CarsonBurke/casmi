"""Fit cross-formula measurement precision end to end on the signed route competitions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import conditional_precision as model
from scripts.discovery import cleavage_fit, event_fit, route_training, scan_marks_fit

ROOT = Path("data/tmp/discovery_conditional_precision_20261212")
MODULE = "scripts.discovery.conditional_precision_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = scan_marks_fit.BATCH, scan_marks_fit.EPOCHS
METRICS = ("order_nll", "top1", "within_precision", "formula_precision", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader
training_table = scan_marks_fit.training_table


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    previous = scan_marks_fit.contract()
    cfg = event_fit.contract(TRIAL, previous["upstream"], model, scan_marks_fit)
    cfg["scan"] = previous
    return cfg


def measure(net, arm, table, ids, cap, target, active):
    args, rows = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = net(*args, table.neighbors[rows.ids], table.scan_context[rows.ids])
    signals = rows.restore(raw)
    groups = model.layout(table.groups[ids])
    powers = net.powers(groups, signals)
    score = net.score(groups, table.prior[ids], signals, powers)
    loss = cleavage_fit.objective(score.masked_fill(~groups.valid, -torch.inf), target, active)
    with torch.no_grad():
        keep = active & (target < score.size(1))
        stats = torch.cat((groups.mean(powers.within), powers.formula), dim=1)
        summary = torch.where(keep[:, None], stats, 0).sum(0)
    return torch.cat((loss[:2], summary, loss[2:])), args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    route_training.main(TRIAL)
