"""Plug recurrent evidence into the existing physical paths without new measurements."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.inverse import cleavage_features, recurrence_pack
from scripts.discovery import cleavage_fit, path_archive, path_device
from scripts.discovery import recurrence_batch_segments as segments
from scripts.discovery import recurrence_routes_release as rr
from scripts.discovery.refit_model_data import require

DEPENDENCIES = (
    sys.modules[__name__],
    recurrence_pack,
    cleavage_features,
    path_device,
    path_archive,
    segments,
    rr,
    rr.source,
)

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


def _read_segments(role, stage):
    doc, cols = columns(role)
    output = {}
    for column in cols:
        host, gpu, identity = column.read(stage)
        require(path_archive._identity(column.path.lstat()) == identity, "changed segment column")
        output[column.path.name] = host, gpu
    span, _ = output["span"]
    totals = doc["totals"]
    require(
        np.all(span[0] == 0)
        and span[-1].tolist() == [totals["families"], totals["buckets"]]
        and (span[1:] >= span[:-1]).all(),
        "wrong segment span",
    )
    return output


def _stage(column, *, device):
    if column.path.name in ("events", "context", "support", "starts", "off", "span", "local"):
        return path_device._Bytes(column.size, device)
    return None


def _open(role, device):
    stage = partial(_stage, device=device)
    stats, staged = {}, {}
    threads = min(4, grant())
    if threads > 1:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_read_segments, role, stage)
            x = rr.load(
                role, segments.PINS[role], stage=stage, staged=staged, workers=threads - 1, stats=stats
            )
            ids = future.result()
    else:
        x = rr.load(role, segments.PINS[role], stage=stage, staged=staged, workers=1, stats=stats)
        ids = _read_segments(role, stage)

    def open_array(host, opaque):
        require(
            opaque.cursor == len(opaque.data) == host.nbytes and opaque.data.dtype == torch.uint8,
            "incomplete segment transfer",
        )
        dtype = torch.from_numpy(np.empty(0, dtype=host.dtype)).dtype
        return opaque.data.view(dtype).view(*host.shape)

    tensors = {k: open_array(getattr(x, k), opaque) for (_, k), opaque in staged.items()}
    tensors.update({k: open_array(*values) for k, values in ids.items()})
    # 12-byte rows exceed signed int32 byte indexing on FIT. Word indexing fits.
    tensors["events"] = tensors["events"].view(torch.int32)
    tensors["base"] = torch.from_numpy(x.axis[x.owner]).to(device)
    stats.update(
        route_pin=x.sha256,
        segment_pin=PINS[role],
        role=role,
        loader_workers=threads,
        resident_bytes=sum(v.nbytes for v in tensors.values()),
    )
    return x, ids["span"][0], tensors, stats


def _bind(table, x, role, virtual):
    require(table.store.width == 128 and x.role == role, "changed recurrent role")
    if role == "fit":
        proof = table.proof
        require(
            virtual is None
            and proof["role"] == role
            and proof["menu"] == x.origin["menu"]
            and proof["bridges"] == x.origin["bridge"]
            and proof["paths"] == x.origin["paths"]
            and proof["virtual"] == len(x.owner) == table.router.pad,
            "unexpected raw FIT placement",
        )
    else:
        from scripts.discovery import observed_two_channel_release

        require(
            virtual is not None and x.origin["paths"] == observed_two_channel_release.PIN,
            "missing signed products",
        )
        x.bind(virtual)
        require(
            torch.equal(table.store.index, path_device._upload(virtual.index)),
            "different raw virtual addressing",
        )


def _attach(table, role, virtual, epochs, batch, stats):
    begin = perf_counter()
    require(role in PINS and not hasattr(table, "recurrent"), "unknown or repeated role")
    if epochs is None:
        epochs = 4 if role == "fit" else 1
    x, span, tensors, metrics = _open(role, table.store.c_off.device)
    _bind(table, x, role, virtual)
    ids, _, sentinel = cleavage_fit.schedule(table.cost, epochs, batch)
    require(sentinel == table.sentinel, "changed path schedule")
    size = budget(table.cost, ids, x.owner, x.off, span, physical=role == "fit")
    table.recurrent = recurrence_pack.Store(
        table.store.c_off,
        table.extra.r_off,
        table.cap,
        (size.slots, size.families, size.groups),
        **tensors,
    )
    if stats is not None:
        stats["recurrence"] = dict(**metrics, budget=size.describe(), ready_s=perf_counter() - begin)
    return x, size


def attach(table, role="fit", *, virtual=None, epochs=None, batch=128, stats=None):
    """Attach in place. Use rows.ids on FIT and the unmodified ids on raw products."""
    _attach(table, role, virtual, epochs, batch, stats)
    return table
