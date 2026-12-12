"""Fit whole-product site attention on the unaltered charge training table."""

from __future__ import annotations

import sys
from pathlib import Path

from casmi.inverse import product_site_attention as model
from scripts.discovery import charge_flux_fit as charge
from scripts.discovery import event_fit

ROOT = Path("data/tmp/discovery_product_site_attention_20261212")
MODULE = "scripts.discovery.product_site_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = charge.BATCH, charge.EPOCHS
METRICS = charge.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
measure = charge.measure
training_table = charge.training_table


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    ancestor = charge.contract()
    cfg = event_fit.contract(TRIAL, ancestor["upstream"], model, charge)
    return dict(cfg, occupancy=ancestor)


if __name__ == "__main__":
    charge.previous.main(TRIAL)
