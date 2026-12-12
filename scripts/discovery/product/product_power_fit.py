"""Cross-formula physical fits with explicit competition for measured ion power."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import cross_formula
from casmi.inverse import product_power as model
from scripts.discovery import cross_formula_fit as base
from scripts.discovery import event_fit, route_training

ROOT = Path("data/tmp/discovery_conditional_product_power_20261212")
MODULE = "scripts.discovery.product_power_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = base.BATCH, base.EPOCHS
METRICS = ("loss_per_reached", "nll", "top1", "true_power", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader
training_table = base.training_table
DEPENDENCIES = (model, base, *base.DEPENDENCIES)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    return event_fit.contract(TRIAL, base.contract()["upstream"], *DEPENDENCIES)


def objective(arm, prediction, power, prior, groups, target, active):
    report = cross_formula.objective("cross", prediction, prior, groups, target, active)
    reached = (target < prior.size(1)) & active
    true = power.gather(1, torch.where(reached, target, 0)[:, None]).squeeze(1)
    benefit = torch.where(reached, true, 0).sum()
    loss, order, hits, count = report.unbind()
    if arm == "assisted":
        loss = loss - 0.5 * benefit
    return torch.stack((loss, order, hits, benefit, count))


def measure(net, arm, table, ids, cap, target, active):
    args, rows = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inputs = model.erase(*args, table.neighbors[rows.ids])
        allocation = model.Allocation(args[1], args[0][3]) if net.predict else None
        delta, benefit = net.response(inputs, allocation)
    loss = objective(
        arm, rows.restore(delta), rows.restore(benefit), table.prior[ids], table.groups[ids], target, active
    )
    return loss, args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    route_training.main(TRIAL)
