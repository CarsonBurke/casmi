"""Conditional isomer recognition versus calibrated raw acquisition competition."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import (
    cleavage,
    cleavage_environment,
    cleavage_features,
    cleavage_pack,
    cleavage_two_features,
    cleavage_two_pack,
    ion_hazard,
    path_fast,
    path_fused,
    path_kernels,
    path_marginal,
    path_ops,
    path_primary,
    path_reader,
    yield_reader,
)
from casmi.inverse import cross_formula as model
from scripts.discovery import (
    event_fit,
    fit_routes_menu,
    fit_routes_table,
    fit_routes_target,
    fit_routes_two,
    path_archive,
    path_device,
    path_reader_fit,
    route_training,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cross_formula_20261212")
MODULE = "scripts.discovery.cross_formula_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = 128, 4
METRICS = ("loss_per_reached", "nll", "top1", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader
MENU = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
TARGET = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"
PATHS = "971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f"
DEPENDENCIES = (
    model,
    route_training,
    fit_routes_menu,
    fit_routes_table,
    fit_routes_target,
    fit_routes_two,
    path_reader_fit,
    path_archive,
    path_device,
    cleavage,
    cleavage_environment,
    cleavage_features,
    cleavage_pack,
    cleavage_two_pack,
    cleavage_two_features,
    ion_hazard,
    yield_reader,
    path_fast,
    path_fused,
    path_reader,
    path_kernels,
    path_ops,
    path_marginal,
    path_primary,
)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    require(len(PATHS) == 64, "missing authenticated K2 support")
    return event_fit.contract(TRIAL, dict(role="fit", menu=MENU, paths=PATHS, target=TARGET), *DEPENDENCIES)


def training_table(stats):
    table = fit_routes_table.Table(pin=PATHS, arm="joint", epochs=EPOCHS, batch=BATCH, stats=stats)
    extra = route_training.extras(MENU)
    visible = np.isfinite(table.offsets.joint)
    require(
        table.proof["menu"] == MENU
        and np.array_equal(extra["groups"] >= 0, visible)
        and np.isfinite(extra["mass"][:, 0]).all(),
        "inconsistent physical competitions",
    )
    table.groups = path_device._upload(extra["groups"])
    table.transfer = path_device._upload(table.offsets.transfer)
    table.neighbors = yield_reader.cache(table.peaks)
    full = path_device._upload(extra["mass"][:, 0].copy())
    table.description = model.Coverage.describe(table.prior, full)
    require((table.description[0] <= full + 0.001).all().item(), "selected mass exceeds full partition")
    table.proof = dict(table.proof, target=TARGET)
    return table


def measure(net, arm, table, ids, cap, target, active):
    args, rows = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inputs = (*args, table.neighbors[rows.ids])
        delta = net.response(*inputs) if arm == "separated" else net(*inputs)
    prior = table.transfer if arm == "blind" else table.prior
    description = tuple(x[ids] for x in table.description) if arm == "outside" else None
    loss = model.objective(
        arm,
        rows.restore(delta),
        prior[ids],
        table.groups[ids],
        target,
        active,
        coverage=net.coverage,
        description=description,
    )
    return loss, args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    route_training.main(TRIAL)
