"""Fit predictive and inclusive ion effects beside the fixed scalar learning trajectory."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import predictive_ion as model
from scripts.discovery import list_calibration_fit as parent

ROOT = Path("data/tmp/discovery_predictive_ion_20261212")
MODULE = "scripts.discovery.predictive_ion_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = ("shared",)
BATCH, EPOCHS = parent.BATCH, parent.EPOCHS
METRICS = ("sum_nll", "predictive_first", "scalar_nll", *(arm + "_nll" for arm in model.POLICIES), "reached")
TRIAL = sys.modules[__name__]
base = parent.base
make = model.Reader
training_table = parent.training_table


def declaration(root):
    return base.event_fit.declaration(TRIAL, root)


def contract():
    previous = parent.contract()
    cfg = base.event_fit.contract(TRIAL, previous["upstream"], model, parent, parent.model)
    return dict(cfg, ancestor=previous)


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = base.parent.features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        parts = net(*args)
    first = table.router.start[ids]
    scores = net.rank_all(
        table.prior[ids],
        table.native[ids],
        rows.restore(parts),
        table.groups[ids],
        table.list_packed[ids],
        table.list_environment[ids],
        table.list_public[ids],
        table.peaks[first],
        table.scan_context[first],
    )
    losses = {k: base.cleavage_fit.objective(z, target, active) for k, z in scores.items()}
    nlls = torch.stack([losses[k][0] for k in ("scalar", *model.POLICIES)])
    totals = torch.stack((nlls.sum(), losses["predictive"][1], *nlls.unbind(), losses["scalar"][-1]))
    return totals, base.parent.invalid(args)


if __name__ == "__main__":
    base.main(TRIAL)
