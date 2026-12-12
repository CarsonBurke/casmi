"""Plug recurrent evidence into the existing physical paths without new measurements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.discovery import path_archive
from scripts.discovery import recurrence_batch_segments as segments
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery.refit_model_data import require

PINS = {
    "fit": "3efe16b450c2f373dbe57b3854b04f2ae5541adb582a2fa8d5b0e6ef84f941f6",
    "history": "575347c3896c808b5480b6e5d2aae7ad03a27efc3175cf5c1a506880fa377dd8",
    "prospective": "1ceda687a9d3e93f530e7697dfd15bbe065248e99fe8cf77754860c5161dc6bf",
}


def columns(role):
    require(role in PINS, "unknown recurrent role")
    root = segments.ROOT / role
    doc = path_archive._receipt(root, PINS[role], segments.binding(role))
    size = doc["size"]
    original, _ = rr.columns(role, segments.PINS[role])
    require(
        size == original["size"] and doc["totals"]["buckets"] == sum(original["stats"]["support"]),
        "crossed segment size",
    )
    return doc, path_archive._columns("segments", root, segments.layout(size), doc["files"])


@dataclass(frozen=True)
class Budget:
    slots: int
    families: int
    groups: int
    volumes: np.ndarray

    def describe(self):
        limits = np.array((self.slots, self.families, self.groups))
        work = self.volumes.reshape(-1, 3)
        return dict(
            limit=limits.tolist(),
            useful=(work.mean(0) / limits).tolist(),
            quantile=np.percentile(work, [0, 50, 95, 100], axis=0).tolist(),
        )


def budget(cost, ids, owner, off, span, *, physical):
    """Use the exact parent schedule; rows include cheap padding owners."""
    require(
        off.shape == (len(owner) * rr.K + 1,)
        and span.shape == (len(off), 2)
        and span.dtype == off.dtype == np.int32
        and owner[0] == 0
        and np.isin(np.diff(owner), [0, 1]).all()
        and len(cost) == (owner[-1] + 1 if physical else len(owner))
        and ids.ndim == 3
        and ids.min() >= 0
        and ids.max() < len(cost),
        "incompatible owner schedule",
    )
    totals = np.column_stack((off[:: rr.K], span[:: rr.K]))
    if physical:
        begin = np.r_[True, owner[1:] != owner[:-1], True]
        totals = totals[begin]
    counts = np.diff(totals, axis=0)
    require(
        (totals[0] == 0).all()
        and np.all(counts >= 0)
        and np.all(counts[:, 1] <= counts[:, 2])
        and np.all(counts[:, 2] <= counts[:, 0]),
        "invalid recurrent span",
    )
    volume = counts[ids].sum(2)
    cap = tuple(max(256, (int(x) + 255) // 256 * 256) for x in volume.max((0, 1)))
    return Budget(*cap, volume)
