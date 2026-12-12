"""Fit directed signatures over the immutable OOF native Structure menus."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import cleavage, cleavage_features, cleavage_pack
from casmi.inverse import trajectory_ladder as model
from scripts.discovery import (
    cleavage_fit,
    event_fit,
    ion_bridge,
    rel_issue,
    rel_issue_release,
    rel_reader_data,
    rel_site_inputs,
)
from scripts.discovery import trajectory_ladder_inputs as source
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT
MODULE = "scripts.discovery.trajectory_ladder_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = 128, 4
METRICS = ("order_nll", "top1", "reached")
TRIAL = sys.modules[__name__]
PIN = "8a0f59b410edd3223dc942bac4cf0004ac0a5160aaf83ad19fdc025b9c9816bd"
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def binding():
    return dict(
        **rel_reader_data.binding("fit"),
        input=source.binding("fit"),
        oof=rel_issue_release.OOF,
        tape=rel_issue_release.TAPE,
        support=PIN,
    )


def contract():
    return event_fit.contract(
        TRIAL,
        binding(),
        model,
        cleavage,
        cleavage_features,
        cleavage_pack,
        ion_bridge,
        rel_issue,
        rel_site_inputs,
        rel_reader_data,
        source,
    )


class Table:
    """Only native scores, drawings and measured FIT tuples enter the trainer."""

    def __init__(self, role):
        require(role == "fit", "training-only physical projection")
        proof = binding()
        bridge = ion_bridge.load(role)
        site = rel_site_inputs.load(role)
        menu = rel_issue.load_fit()
        pack, doc = source.load(role, PIN)
        require(
            bridge.role == menu.role == role
            and bridge.sha256 == proof["input"]["bridge"]
            and bridge.menu == site.menu == menu.sha256 == proof["menu"]
            and site.sha256 == proof["sites"]
            and np.array_equal(site.index, bridge.index)
            and np.array_equal(bridge.sid[site.index], menu.sid)
            and (bridge.values[:, 0, 9] >= 1).all(),
            "misaligned FIT physical keys",
        )
        self.store = cleavage_pack.Store(bridge, site.unique, "cuda")
        self.cost = self.store.cost
        require(
            int(self.cost[:, 0].sum()) == len(pack["alias"]) == doc["stats"]["physical"],
            "changed cut-address support",
        )
        put = rel_reader_data.upload
        self.ions = put(bridge.values)
        self.prior = put(menu.scores).masked_fill(self.store.index == 0, -torch.inf)
        self.alias = put(pack["alias"])
        self.moments = put(pack["moments"])
        self.proof = dict(**proof, n=len(menu.owners), width=self.store.width)

    def __len__(self):
        return len(self.cost)

    def batch(self, ids, capacity, path):
        b = self.store.batch(ids, *capacity)
        x = self.ions[ids]
        width = self.store.width
        moments = model.gather(ids, width, b, self.store.c_off, self.alias, self.moments) if path else None
        return (
            b,
            cleavage_features.sides(b),
            cleavage_features.marks(b, x, width),
            x[:, 0, 9],
            width,
            x.size(1),
            moments,
        )


def measure(net, arm, table, ids, cap, target, active):
    args = table.batch(ids, cap, arm == "ladder")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    return cleavage_fit.objective(table.prior[ids] + delta, target, active), args[0].overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
