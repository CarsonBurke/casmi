"""Bind immutable assignment ancestry to a verified physical event table."""

from __future__ import annotations

import numpy as np
import torch

from casmi.inverse import fragment_lineage_pack
from scripts.discovery import cleavage_fit, fragment_lineage, path_archive, path_device, path_ladder_virtual
from scripts.discovery import fragment_lineage_project as project
from scripts.discovery.refit_model_data import require

PINS = {
    "fit": "a8da05c547a9a1600be8a03b75b6ac280655a69cc75e262015cab146dd90d06f",
    "historical": "76e6fc2c743c38415b79373dfa6fbcc452df5ae4f0ea662019680f6ebb196c4f",
    "history-full": "83cf4e757168168619c1f03898663f41438979fd964be305c5ed1964358a1bb0",
    "history-products": "01a1a2c466a553a1296d2e896edc1f9d432521d71dc843b0b904b84c3f60deb8",
    "prospective-full": "d540606b5aaea25433652f639bba0beda1c99092249512ae5edc3023b944af17",
    "prospective-products": "9683ad46da1c407663863fa5ef91044130604bde72d7f50ec5e79224653610bb",
    "receiver": "9bf88e3d857985786892fbd65b895c61ae39efbb4e871eb5da0f36c32916297e",
}
DEPENDENCIES = (project, fragment_lineage, fragment_lineage_pack)


def receipt(role, policy=""):
    key = project.key(role, policy)
    pin = PINS[key]
    return (
        project.ROOT / key,
        pin,
        path_archive._receipt(project.ROOT / key, pin, project.binding(role, policy)),
    )


def capacity(table, sizes, epochs, batch):
    if hasattr(table, "router"):
        starts = table.router.start.cpu().numpy()
        sizes = np.add.reduceat(sizes, starts, dtype=np.int64)
    require(len(sizes) == len(table.cost), "different adjacency owners")
    order, _, sentinel = cleavage_fit.schedule(table.cost, epochs, batch)
    require(sentinel == table.sentinel, "schedule changed")
    counts = sizes[order].sum(2)
    return max(256, (int(counts.max()) + 255) // 256 * 256)


def attach(table, role, *, epochs=1, batch=128, policy="", virtual=None):
    root, pin, doc = receipt(role, policy)
    n, w = doc["shape"]
    step = doc["step"]
    fit = role == "fit"
    if virtual is None:
        require(
            not policy
            and table.proof["role"] == role
            and all(table.proof[k] == v for k, v in doc["binding"]["source"].items()),
            "crossed physical ancestry inputs",
        )
    else:
        require(
            virtual.role == role
            and virtual.policy == policy
            and virtual.sha256 == doc["binding"]["source"]["bridges"]
            and virtual.menu == doc["binding"]["source"]["menu"],
            "crossed virtual ancestry inputs",
        )
    require(
        not hasattr(table, "lineage")
        and 0 < step <= w
        and w % step == 0
        and table.store.index.shape == (n + int(fit), w)
        and len(table.store.hits) == doc["primary"]
        and table.extra.hits.numel() * table.extra.hits.element_size() == doc["secondary"] * 8,
        "changed lineage axes",
    )
    spec = dict(offset=("<i4", (n * (w // step) + 1,)), pairs=("<u2", (doc["edges"], 2)))
    off, codes = path_archive._columns("lineage", root, spec, doc["files"])
    offsets, _, _ = off.read()
    require(offsets[0] == 0 and offsets[-1] == doc["edges"] and (np.diff(offsets) >= 0).all(), "bad CSR")
    sizes = np.diff(offsets[:: w // step])
    cap = capacity(table, sizes, epochs, batch)
    if fit:
        offsets = np.r_[offsets, np.full(w // step, offsets[-1], np.int32)]
    pairs = path_ladder_virtual._mount([codes], table.store.device).view(torch.int32)
    table.lineage = fragment_lineage_pack.Store(
        table.store.h_off, table.extra.h_off, w, path_device._upload(offsets), pairs, step, cap
    )
    if virtual is None:
        table.proof = dict(table.proof, ancestry=pin)
    print("lineage", role, policy, doc["edges"], cap, flush=True)
    return table
