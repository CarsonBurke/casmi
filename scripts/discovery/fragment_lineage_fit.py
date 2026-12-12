"""Fit measured fragment ancestry on the common cross-formula geometry axis."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import fragment_lineage as model
from casmi.inverse import fragment_lineage_features as features
from casmi.inverse import withheld_ion
from scripts.discovery import cleavage_fit, event_fit, fragment_lineage_validate, route_training
from scripts.discovery import cooperative_cleavage_fit as parent
from scripts.discovery import fragment_lineage_table as linkage

ROOT = linkage.project.ROOT / "reader"
MODULE = "scripts.discovery.fragment_lineage_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = parent.BATCH, parent.EPOCHS
METRICS = parent.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    base = parent.contract()
    inputs = dict(**base["upstream"], ancestry=linkage.PINS["fit"])
    cfg = event_fit.contract(
        TRIAL,
        inputs,
        model,
        features,
        fragment_lineage_validate,
        withheld_ion,
        parent,
        linkage,
        *linkage.DEPENDENCIES,
    )
    cfg["physical"] = base
    return cfg


def training_table(stats):
    table = parent.training_table(stats)
    linkage.attach(table, "fit", epochs=EPOCHS, batch=BATCH)
    fragment_lineage_validate.check(table)
    return table


def assemble(table, rows, physical):
    args = parent.features(table, rows, physical)
    ids = rows.ids if isinstance(rows, parent.geometry.fit_routes_table.Rows) else rows
    links = table.lineage(ids, len(args[0][0].hit), len(args[3].batch.hit))
    return (*args, features.describe(args[0], args[1], args[3], links))


def invalid(args):
    return parent.invalid(args[:-1]) | args[-1].links.overflow


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = assemble(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    loss = cleavage_fit.objective(table.prior[ids] + rows.restore(delta), target, active)
    return loss, invalid(args)


if __name__ == "__main__":
    route_training.main(TRIAL)
