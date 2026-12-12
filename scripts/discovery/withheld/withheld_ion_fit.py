"""Fit the posterior over mutually supporting paths on complete presented menus."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import path_primary, posterior_award, yield_reader
from casmi.inverse import withheld_ion as model
from scripts.discovery import cleavage_fit, event_fit, path_archive, path_device, yield_reader_fit

ROOT = Path("data/tmp/discovery_withheld_ion_20261212")
MODULE = "scripts.discovery.withheld_ion_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = yield_reader_fit.BATCH, yield_reader_fit.EPOCHS
METRICS = ("loss", "nll", "top1", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader
binding = yield_reader_fit.binding
SMOOTHING = {"sharp": 0.02, "smooth": 0.10}


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    cfg = event_fit.contract(
        TRIAL,
        binding("fit"),
        model,
        posterior_award,
        path_primary,
        path_device,
        path_archive,
        yield_reader_fit,
    )
    cfg["physical"] = yield_reader_fit.contract()
    cfg["smoothing"] = SMOOTHING
    return cfg


class Table(path_device.Table):
    def __init__(self, role):
        super().__init__(role)
        self.neighbors = yield_reader.cache(self.peaks)


def objective(logits, target, active, arm):
    nll, hits, count = cleavage_fit.objective(logits, target, active)
    loss = nll
    if arm in SMOOTHING:
        # In this objective the posterior is conditional on reaching the
        # returned inventory. It must not assign credit to a missed answer.
        use = active & (target < logits.size(1))
        risk = posterior_award.award_loss(
            logits.softmax(-1), target, tau=SMOOTHING[arm], available=torch.isfinite(logits)
        )
        loss = nll + torch.where(use, risk, 0).sum()
    return torch.stack((loss, nll, hits, count))


def measure(net, arm, table, ids, cap, target, active):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        increments = net(*args, table.neighbors[ids])
    result = objective(table.prior[ids] + increments, target, active, arm)
    return result, args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
