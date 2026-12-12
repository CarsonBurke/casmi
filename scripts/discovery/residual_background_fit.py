"""Signed FIT-only comparison of two measured residual backgrounds."""

from __future__ import annotations

import sys
from pathlib import Path

from casmi.inverse import residual_background as model
from casmi.inverse import residual_density, residual_density_cuda
from scripts.discovery import cross_formula_fit as raw
from scripts.discovery import event_fit, route_training

ROOT = Path("data/tmp/discovery_residual_background_20261212")
MODULE = "scripts.discovery.residual_background_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = raw.BATCH, raw.EPOCHS
METRICS = raw.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
training_table = raw.training_table
DEPENDENCIES = (model, residual_density, residual_density_cuda, raw, *raw.DEPENDENCIES)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    return event_fit.contract(TRIAL, raw.contract()["upstream"], *DEPENDENCIES)


def measure(net, arm, table, ids, cap, target, active):
    return raw.measure(net, "cross", table, ids, cap, target, active)


if __name__ == "__main__":
    route_training.main(TRIAL)
