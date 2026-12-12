"""Additional physical input table for a frozen native-root intervention.

This table keeps the original candidate ordering, measured support, cut rows,
losses and identity masks. Only the four root bytes and directional chemical
features of a truncated drawing are replaced, on a newly packed batch.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch

from casmi.inverse import cleavage_features, cleavage_overlay, cleavage_pack
from scripts.discovery import (
    cleavage_base,
    cleavage_fit,
    cleavage_overlay_issue,
    ion_bridge,
    ion_bridge_live,
    ion_hazard_issue,
    rel_reader_data,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "28e5a2344e37344b26a70093bcbacee417c3564a66555f3a5847a69b1f02c80f"
TRAIN = ion_hazard_issue.TRAIN
ARMS = ion_hazard_issue.ARMS
COMPARISONS = ion_hazard_issue.COMPARISONS
PRIMARY = ion_hazard_issue.PRIMARY


@lru_cache(maxsize=2)
def released(axis):
    """Authenticate once per process. CPU mappings are private and never written."""
    root = cleavage_overlay_issue.TARGET
    receipt = root / "receipt.json"
    require(
        axis in ("catalogue", "literal")
        and root.resolve() == root.absolute()
        and not receipt.is_symlink()
        and data.digest(receipt) == PIN,
        "different raw overlay",
    )
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == cleavage_overlay_issue.binding(), "changed raw source")
    fields = {}
    for name in cleavage_overlay_issue.KEYS:
        meta = doc["stats"][axis][name]
        path = root / (axis + "." + name + ".npy")
        require(
            not path.is_symlink()
            and path.stat().st_size == meta["size"]
            and data.digest(path) == meta["sha"],
            "unverified atom statistics",
        )
        fields[name] = np.load(path, mmap_mode="c", allow_pickle=False)
    return cleavage_overlay.Native(**fields)


class Activation:
    """Shared hook for signed and virtual input tables. Never patches a module."""

    def activate(self, bridge, sites, raw):
        lookup = raw.locate(bridge, sites)
        self.overlay = cleavage_overlay.Overlay(raw, lookup, self.sites.device)
        self.affected = lookup >= 0

    def context(self, ids, cap, chemical=True):
        b = self.store.batch(ids, *cap)
        index = self.store.index[ids]
        ctx = self.overlay.apply(
            self.sites, index, b.cut, b.candidate, b.cut_live, b.roots, chemical=chemical
        )
        x = self.peaks[ids]
        width = self.store.width
        sides = cleavage_features.sides(b)
        marks = cleavage_features.marks(b, x, width)
        return (b, sides, marks, x[:, 0, 9], width, x.size(1)), x, ctx

    def batch(self, ids, capacity):
        return self.context(ids, capacity, False)[0]

    def ring_context(self, ids, packed, chemical=True):
        """Apply before decoding K2 roots on a fresh ring batch."""
        return self.overlay.apply(
            self.sites,
            self.store.index[ids],
            packed.ring,
            packed.ring_candidate,
            packed.ring_live,
            packed.ring_roots,
            chemical=chemical,
        )


class Table(Activation, TRAIN.Table):
    """Open each heavy input once, sharing the original release checks."""

    def __init__(self, role):
        source = cleavage_fit.binding(role)
        offsets = cleavage_base.load(role)
        if role == "historical":
            bridge = ion_bridge_live.load()
            sites = ion_bridge_live.unique_sites()
        else:
            bridge = ion_bridge.load(role)
            draws = rel_site_inputs.load(role)
            require(
                draws.menu == source["menu"]
                and draws.sha256 == source["sites"]
                and np.array_equal(draws.index, bridge.index),
                "changed site ordering",
            )
            sites = draws.unique
        require(
            bridge.menu == offsets.menu == source["menu"]
            and bridge.role == role
            and bridge.sha256 == source["bridges"]
            and offsets.sha256 == source["offsets"]
            and np.array_equal(bridge.index != 0, np.isfinite(offsets.transfer))
            and bridge.values.shape == (len(bridge.index), 96, 16)
            and (bridge.values[:, 0, 9] >= 1).all(),
            "changed event or candidate axes",
        )
        self.store = cleavage_pack.Store(bridge, sites, "cuda")
        self.peaks = rel_reader_data.upload(bridge.values)
        self.offsets = offsets
        self.prior = rel_reader_data.upload(offsets.transfer)
        self.proof = dict(**source, n=len(bridge.index), width=self.store.width, overlay=PIN)
        self.sites = rel_reader_data.upload(sites)
        self.cost = self.store.cost
        self.activate(bridge, sites, released("literal" if role == "historical" else "catalogue"))


def corrections(nets, table, ids, cap):
    args = table.context(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = [nets[k](*args) for k in TRAIN.ARMS]
        erased = nets["environment"](args[0], args[1], None)
    return torch.stack((*effects, erased, *effects)), args[0][0].overflow
