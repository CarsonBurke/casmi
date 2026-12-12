"""Fit rate-compensated primary fragment models and matched smooth chemical controls."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.inverse import ion_hazard as model
from scripts.discovery import cleavage_fit, event_fit, rel_reader_data, rel_site_inputs

ROOT = Path("data/tmp/discovery_ion_hazard_20261212")
MODULE = "scripts.discovery.ion_hazard_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = cleavage_fit.BATCH, cleavage_fit.EPOCHS
METRICS = ("order_nll", "top1", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    from casmi.inverse import cleavage_environment

    return event_fit.contract(TRIAL, cleavage_fit.binding("fit"), model, cleavage_environment)


def context(table, ids, cap, chemical=True):
    from casmi.inverse import cleavage_environment

    batch = table.batch(ids, cap)
    k1 = batch[0]
    env = None
    if chemical:
        env = cleavage_environment.environment(
            table.sites, table.store.index[ids], k1.cut, k1.candidate, k1.cut_live
        )
    return batch, table.peaks[ids], env


class Table(cleavage_fit.Table):
    def __init__(self, role):
        super().__init__(role)
        self.cost = self.store.cost
        if role == "historical":
            sites = cleavage_fit.ion_bridge_live.unique_sites()
        else:
            sites = rel_site_inputs.load(role).unique
        self.sites = rel_reader_data.upload(sites)


def measure(net, arm, table, ids, cap, target, active):
    inputs = context(table, ids, cap, net.chemical is not None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        increments = net(*inputs)
    result = cleavage_fit.objective(table.prior[ids] + increments, target, active)
    return result, inputs[0][0].overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
