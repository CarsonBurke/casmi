"""Fit a single joint assignment model on physical first and second products."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from casmi.inverse import (
    cleavage_environment,
    cleavage_features,
    cleavage_pack,
    cleavage_two_features,
    cleavage_two_pack,
    ion_hazard,
)
from casmi.inverse import path_reader as model
from scripts.discovery import (
    cleavage_base,
    cleavage_fit,
    event_fit,
    ion_bridge,
    ion_bridge_live,
    ion_two_cut,
    ion_two_cut_issue,
    ion_two_cut_release,
    rel_reader_data,
    rel_site_inputs,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_reader_20261212")
MODULE = "scripts.discovery.path_reader_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = 128, 4
METRICS = ("order_nll", "top1", "reached")
TRIAL = sys.modules[__name__]
make = model.Reader


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def binding(role):
    return dict(**cleavage_fit.binding(role), paths=getattr(ion_two_cut_release, role.upper()))


def contract():
    return event_fit.contract(
        TRIAL,
        binding("fit"),
        model,
        ion_hazard,
        cleavage_environment,
        cleavage_features,
        cleavage_two_pack,
        cleavage_two_features,
        ion_two_cut,
        ion_two_cut_issue,
    )


def budget(cost1, cost2, epochs, batch=BATCH):
    """Use the two-axis scheduler, then bound each physical address axis exactly."""
    # The total bonds and event counts dominate memory traffic. Replay
    # the same deterministic schedule when producing the graph inputs.
    cost = cost1 + cost2
    ids, _, sentinel = cleavage_fit.schedule(cost, epochs, batch)
    sizes = np.concatenate((cost1, cost2), axis=1)[ids].sum(2)
    cap = tuple(int(max(256, (c + 255) // 256 * 256)) for c in sizes.max((0, 1)))
    return cost, sentinel, cap


class Physical:
    """Shared device store for masked menus and raw acquisition hypotheses."""

    def __init__(self, bridge, two, sites, *, epochs=1):
        self.store = cleavage_pack.Store(bridge, sites, "cuda")
        self.extra = cleavage_two_pack.Store(self.store, bridge, two, sites)
        self.peaks = rel_reader_data.upload(bridge.values)
        self.sites = rel_reader_data.upload(sites)
        self.cost, self.sentinel, self.cap = budget(self.store.cost, self.extra.cost, epochs)
        volume = np.concatenate((self.store.cost, self.extra.cost), axis=1).sum(0)
        useful = volume / np.array(self.cap) / ((len(self.cost) + BATCH - 1) // BATCH)
        print("Four capacities", self.cap, "useful", useful.tolist(), flush=True)

    def batch(self, ids, capacity):
        require(capacity == self.sentinel, "unexpected path budget")
        c, h, r, e = self.cap
        one = self.store.batch(ids, c, h)
        two = self.extra.batch(ids, c, r, e)
        width = self.store.width
        x, index = self.peaks[ids], self.store.index[ids]
        env = cleavage_environment.environment(self.sites, index, one.cut, one.candidate, one.cut_live)
        env_ring = cleavage_environment.environment(
            self.sites, index, two.ring, two.ring_candidate, two.ring_live
        )
        primary = (
            one,
            cleavage_features.sides(one),
            cleavage_features.marks(one, x, width),
            x[:, 0, 9],
            width,
            x.size(1),
        )
        second = model.Second(
            two,
            cleavage_two_features.roots(two),
            env_ring,
            cleavage_two_features.sides(one, two),
            cleavage_two_features.marks(two, x, width),
        )
        return primary, x, env, second


class Table(Physical):
    def __init__(self, role):
        source = binding(role)
        self.offsets = cleavage_base.load(role)
        if role == "historical":
            bridge = ion_bridge_live.load()
            sites = ion_bridge_live.unique_sites()
        else:
            bridge = ion_bridge.load(role)
            atom = rel_site_inputs.load(role)
            require(
                atom.menu == bridge.menu
                and atom.sha256 == source["sites"]
                and np.array_equal(atom.index, bridge.index),
                "wrong physical positions",
            )
            sites = atom.unique
        two = ion_two_cut.load(role, bridge)
        require(
            bridge.role == two.role == role
            and bridge.menu == two.menu == self.offsets.menu == source["menu"]
            and bridge.sha256 == two.bridge == source["bridges"]
            and two.sha256 == source["paths"]
            and self.offsets.sha256 == source["offsets"]
            and np.array_equal(np.isfinite(self.offsets.transfer), bridge.index != 0)
            and (bridge.values[:, 0, 9] >= 1).all(),
            "unaligned path witnesses",
        )
        super().__init__(bridge, two, sites, epochs=EPOCHS if role == "fit" else 1)
        self.prior = rel_reader_data.upload(self.offsets.transfer)
        self.proof = dict(
            **source,
            n=len(bridge.index),
            width=self.store.width,
            capacity=list(self.cap),
            events=len(two.hits),
        )

    def __len__(self):
        return len(self.cost)


def measure(net, arm, table, ids, cap, target, active):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        increments = net(*args)
    result = cleavage_fit.objective(table.prior[ids] + increments, target, active)
    return result, args[0][0].overflow | args[3].batch.overflow


if __name__ == "__main__":
    event_fit.main(TRIAL)
