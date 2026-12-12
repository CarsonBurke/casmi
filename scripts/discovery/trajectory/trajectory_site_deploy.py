"""Attach a lossless directed traversal to an authorized deployment mixture.

Use activate(table, prepared) for the existing 39954 conditional mixture.
Call reschedule(table) after any update to its mixing schedule. The joint
raw-carrier mixture uses project(...) below with its incremental native axis.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.inverse import trajectory_site_deploy as model
from casmi.inverse import yield_reader
from scripts.discovery import deployment_repeat, path_archive, path_device
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_archive as archive
from scripts.discovery import trajectory_site_deploy_build as build
from scripts.discovery import trajectory_site_fit as fit
from scripts.discovery import trajectory_site_transfer as transfer
from scripts.discovery import trajectory_site_transfer_build as axis
from scripts.discovery import trajectory_site_transfer_store as store
from scripts.discovery.refit_model_data import require

PIN = "7eaca8286bb4658067cd103bd39caced024a77821dc6f7964f1f6460bea43902"
DEPENDENCIES = (model, build, store, transfer, axis, fit, archive)


def native():
    doc = path_archive._receipt(build.ROOT, PIN, build.binding())
    return doc, axis.columns(build.ROOT, doc)


def _slices(release, cols, span, first):
    jobs = []
    for key, (rows, _, count) in release["reuse"].items():
        if key == "routes":
            proof = path_archive._receipt(axis.ROOT, transfer.PIN, axis.binding())
            field = axis.columns(axis.ROOT, proof)["span"]
        else:
            proof = archive.inspect(key, fit.PINS[key])
            field = archive._columns(archive.ROOT / key, proof)[2]
        spans = None if key == "fit" else cols["reuse_" + key].read()[0]
        require(
            (spans is None and field.size == count * 2)
            or (
                spans is not None
                and spans.shape == (rows, 4)
                and spans[-1, 2] + spans[-1, 3] <= field.size // 2
            ),
            "different shared path regions",
        )
        jobs.append((field, span[2 * first : 2 * (first + count)], spans))
        first += count
    return jobs, first


def project(slots, device, *, extension=None):
    doc, cols = native()
    if extension is None:
        geometry = doc
        index1 = archive._columns(archive.ROOT / "fit", archive.inspect("fit", fit.PINS["fit"]))[0]
        alphabet = cols["labels"]
    else:
        geometry, extra = extension
        require(geometry["native"] == [doc["bonds"], doc["pairs"]], "wrong directed extension")
        index1 = extra["index"]
        alphabet = extra["labels"]
    count = geometry["bonds"] * 2
    span = torch.empty(geometry["pairs"] * 2, dtype=torch.uint8, device=device)
    words = torch.empty(count * 4, dtype=torch.uint8, device=device)
    labels = torch.empty(alphabet.size, dtype=torch.uint8, device=device)
    first = cols["words"].size
    jobs = [(cols["words"], words[:first], None), (alphabet, labels, None)]
    more, before = _slices(doc, cols, span, 0)
    jobs.extend(more)
    jobs.append((cols["span"], span[2 * before : 2 * doc["pairs"]], None))
    if extension is not None:
        jobs.append((extra["words"], words[first:], None))
        additional, last = _slices(geometry, extra, span, doc["pairs"])
        jobs.extend(additional)
        require(last == geometry["pairs"], "unmapped final central paths")
    with ThreadPoolExecutor(grant()) as pool:
        heads = [pool.submit(c.read) for c in (index1, cols["index"])]
        list(pool.map(store._transfer, sorted(jobs, key=lambda t: -t[0].size)))
        index = np.empty((sum(len(x) for x in slots.draws), 3), np.int32)
        offset = 0
        for part, rows in zip(heads, slots.draws, strict=True):
            source = part.result()[0]
            require(
                len(rows) == 0 or (rows[0] >= 0 and rows[-1] < len(source) and np.all(np.diff(rows) > 0)),
                "wrong selected drawing order",
            )
            np.take(source, rows, axis=0, out=index[offset : offset + len(rows)], mode="clip")
            offset += len(rows)
    return (
        path_device._upload(index),
        words.view(torch.int32),
        labels.view(torch.int64),
        span.view(torch.int16),
        geometry["degree"],
    )


def activate(table, prepared):
    p = prepared.proof
    doc, _ = native()
    require(
        all(p[k] == table.proof[k] for k in p)
        and p["receipt"] == deployment_repeat.PATH
        and p["labels"] == deployment_repeat.LABELS
        and p["deployment_only"]
        and not p["allow_evaluation"]
        and not p["allow_promotion"]
        and [data.sha(x.bridge.sid) for x in prepared.inputs] == doc["sid"]
        and data.sha(prepared.slots.index) == p["index"],
        "changed deployment support",
    )
    layout = project(prepared.slots, table.store.index.device)
    table.context = model.Store(*layout, table.store.raw_off, table.extra.raw)
    table.proof = dict(table.proof, chemistry=PIN, affected_by_contact=True)
    if not hasattr(table, "neighbors"):
        table.neighbors = yield_reader.cache(table.peaks)
    return reschedule(table)


def reschedule(table):
    table.context.schedule(table.store.index, table.plan.order)
    table.site_plan = table.plan
    return table


def context(table, ids, args):
    require(table.site_plan is table.plan, "reschedule native graph after changed exposure")
    return transfer.context(table, ids, args)
