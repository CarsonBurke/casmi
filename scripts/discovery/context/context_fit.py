"""Conditional physical order with local chemistry, measured analogs and a class objective."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import context_reader as model
from casmi.inverse import relational
from scripts.discovery import (
    analog_memory,
    analog_memory_local,
    analog_memory_local_release,
    analog_memory_release,
    cleavage_fit,
    event_fit,
    fit_projection,
    rel_reader_data,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_context_reader_20261212")
MODULE = "scripts.discovery.context_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
make = model.Reader
BATCH, EPOCHS = cleavage_fit.BATCH, cleavage_fit.EPOCHS
METRICS = ("objective", "order_nll", "class_nll", "top1", "reached")
TRIAL = sys.modules[__name__]


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def binding(role):
    require(role in ("fit", "receiver"), "invalid reference axis")
    return dict(
        **cleavage_fit.binding(role),
        global_refs=getattr(analog_memory_release, role.upper()),
        local_refs=getattr(analog_memory_local_release, role.upper()),
    )


def contract():
    return event_fit.contract(TRIAL, binding("fit"), model, relational, analog_memory, analog_memory_local)


def topology(unique):
    # Retain only the two disjoint, typed radii at each endpoint.
    codes = torch.empty((*unique.shape[:2], 2), device="cuda", dtype=torch.int16)
    for i in range(0, len(codes), 65536):
        end = min(len(codes), i + 65536)
        colors = relational.rooted(rel_reader_data.upload(unique[i:end]))
        codes[i:end].copy_(colors[:, :, 1:3])
    return codes


def channels(role, proof):
    g = analog_memory.load(role)
    a = analog_memory_local.load(role)
    require(
        g.role == a.role == role
        and g.menu == a.menu == proof["menu"]
        and g.sha256 == proof["global_refs"]
        and a.sha256 == proof["local_refs"]
        and np.array_equal(g.owners, a.owners)
        and (role != "fit" or data.sha(g.owners) == fit_projection.OWNERS_SHA),
        "misaligned library",
    )
    return torch.cat((rel_reader_data.upload(g.values), rel_reader_data.upload(a.values)), dim=2)


def check(x, shape):
    require(
        x.shape == (*shape, model.CHANNELS) and torch.isfinite(x).all().item() and x.min().item() >= 0,
        "invalid conservation fields",
    )


class Table(cleavage_fit.Table):
    def __init__(self, role):
        super().__init__(role)
        proof = binding(role)
        self.proof.update(proof)
        self.cost = self.store.cost
        self.support = channels(role, proof)
        check(self.support, self.prior.shape)
        self.colors = topology(rel_site_inputs.load(role).unique)

    def context(self, ids, capacity):
        batch = self.batch(ids, capacity)
        codes = model.endpoints(batch[0], self.store.index[ids], self.colors)
        return batch, codes, self.support[ids]


def measure(net, arm, table, ids, cap, target, active):
    batch, codes, support = table.context(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        change = net(batch, codes, support)
    z = table.prior[ids] + change
    nll, first, reached = cleavage_fit.objective(z, target, active).unbind()
    classes = model.coverage(batch[0], z.shape, batch[-1])
    local = model.class_loss(z, classes, target, active)
    objective = nll + 0.5 * local if arm == "conditional" else nll
    return torch.stack((objective, nll, local, first, reached)), batch[0].overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
