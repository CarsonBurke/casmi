"""One resident, owner-mixed physical training store. Deployment exposure only.

planned = prepare()
table = Table(planned)
# optional path_context_deploy.attach(table, planned)
order, valid, cap = table.schedule()
args, rows = table.batch(ids, cap)
graph = context(table, rows, args)
# use table.neighbors[rows.ids], graph and any exposure-specific features.
# restore each model's increments through rows.restore before the objective.
# include graph.error, args[0][0].overflow and args[3].batch.overflow in guards.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.inverse import internal_loss, yield_reader
from casmi.inverse import trajectory_site_deploy as geometry
from casmi.inverse import trajectory_site_hybrid as packed
from scripts.discovery import deployment_mix, fit_routes_table, path_archive, path_device, rel_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_deploy as geo
from scripts.discovery import trajectory_site_hybrid_build as build
from scripts.discovery import trajectory_site_hybrid_check as oracle
from scripts.discovery import trajectory_site_hybrid_inputs as inputs
from scripts.discovery import trajectory_site_hybrid_plan as planning
from scripts.discovery import trajectory_site_transfer as transfer
from scripts.discovery import trajectory_site_transfer_store as store
from scripts.discovery.refit_model_data import require

REFERENCE = "5c3197f0766eb13dbcadfbc14a130ffe5e08e8cb56694d13cbda38563414aea9"
PIN = planning.PIN
context = transfer.context
DEPENDENCIES = (
    internal_loss,
    inputs,
    *inputs.DEPENDENCIES,
    yield_reader,
    geometry,
    packed,
    geo,
    build,
    oracle,
    planning,
    deployment_mix,
    fit_routes_table,
    path_archive,
    path_device,
    planning.mix,
    planning.mix.mixing,
    planning.repeat,
    *geo.DEPENDENCIES,
)


def reference():
    p = oracle.REFERENCE
    require(p.absolute() == p.resolve() and not p.stat().st_mode & 0o222, "wrong reference file")
    doc = json.loads(rel_issue._read(p, REFERENCE, 65536))
    require(
        doc["plan"] == data.digest(planning.__file__)
        and doc["issuer"] == data.digest(oracle.__file__)
        and all(doc["proof"][k] == v for k, v in planning.policy().items()),
        "changed exposure reference",
    )
    return doc


def prepare():
    return inputs.prepare(reference()["proof"])


class Selected:
    """Verified one-pass projection of aligned 32- or 64-bit records."""

    def __init__(self, destination, starts, ends, dtype):
        self.cursor = self.consumed = 0
        self.destination = destination
        self.starts, self.ends = starts, ends
        self.dtype = dtype
        self.buf = None if starts is None else np.empty(path_archive.CHUNK // dtype.itemsize, dtype)

    def write(self, offset, block):
        word = self.dtype.itemsize
        require(
            self.consumed == offset and not offset % word and not len(block) % word,
            "misaligned compact column",
        )
        self.consumed += len(block)
        x = block.view(self.dtype)
        if self.buf is not None:
            n = store._gather(self.starts, self.ends, offset // word, x, self.buf, 1)
            x = self.buf[:n]
        if len(x):
            end = self.cursor + len(x)
            require(end <= len(self.destination), "oversized compact gather")
            self.destination[self.cursor : end].copy_(torch.from_numpy(x), non_blocking=False)
            self.cursor = end


def _copy(job):
    col, destination, off, rows = job
    starts = ends = None
    if off is not None:
        require(
            len(rows) > 0
            and rows[0] >= 0
            and rows[-1] < len(off) - 1
            and (rows[1:] > rows[:-1]).all()
            and off[0] == 0
            and off[-1] == col.shape[0],
            "invalid compressed selection",
        )
        if len(rows) != len(off) - 1:
            starts = off[rows]
            ends = off[rows + 1]
            starts.setflags(write=False)
            ends.setflags(write=False)
    dtype = np.dtype(np.int32 if destination.dtype == torch.int32 else np.int64)
    _, saved, _ = col.read(lambda _: Selected(destination, starts, ends, dtype))
    require(saved.cursor == len(destination) and saved.consumed == col.size, "short projection")


def _compact(cols, initial, one, two):
    slots = initial.slots
    orig = ("raw", "supplement")
    ptr = [cols[k + "_ptr"].read()[0] for k in orig]
    rows = slots.picks
    events = [x.two.off[:: one.width] for x in initial.inputs]
    require(all(len(p) == len(e) for p, e in zip(ptr, events, strict=True)), "wrong event dictionary order")
    jobs = []

    def combined(name, offsets, selections, kind):
        parts = [off[p + 1] - off[p] for off, p in zip(offsets, selections, strict=True)]
        sizes = [int(x.sum()) for x in parts]
        out = torch.empty(sum(sizes), dtype=kind, device=one.device)
        cursor = 0
        for key, width, off, subset in zip(orig, sizes, offsets, selections, strict=True):
            jobs.append((cols[key + "_" + name], out[cursor : cursor + width], off, subset))
            cursor += width
        return out

    one.inventory = torch.empty(cols["inventory"].size // 8, dtype=torch.int64, device=one.device)
    jobs.append((cols["inventory"], one.inventory, None, None))
    one.cuts = combined("cuts", [x.bridge.cut_off for x in initial.inputs], slots.draws, torch.int64)
    two.ring = combined("ring", [x.two.ring_off for x in initial.inputs], slots.draws, torch.int64)
    two.hits = combined("events", events, rows, torch.int32)
    two.tags = combined("patterns", ptr, rows, torch.int64)
    sizes = np.concatenate([off[p + 1] - off[p] for off, p in zip(ptr, rows, strict=True)])
    global_ptr = planning.mix.offsets(np.r_[sizes, np.int32(0)])
    require(
        global_ptr[-1] == len(two.tags)
        and slots.e_off[-1] == len(two.hits)
        and slots.cut_off[-1] == len(one.cuts)
        and slots.ring_off[-1] == len(two.ring),
        "wrong signed cell count",
    )
    two.ptr = path_device._upload(global_ptr)
    torch.cuda.synchronize()
    with ThreadPoolExecutor(grant()) as workers:
        list(workers.map(_copy, sorted(jobs, key=lambda j: -j[0].size)))


def _pad(x, width):
    return path_device._upload(np.r_[x, np.full(width, x[-1], x.dtype)])


def _physical(initial, one, two, device):
    x, s = initial.inputs, initial.slots
    copy = deployment_mix.Transfer(device)
    one.device = two.device = device
    one.width = two.width = s.index.shape[1]
    two.k1 = one
    one.index = path_device._upload(np.vstack((s.index, np.zeros(one.width, np.int32))))
    one.raw_off = path_device._upload(s.cut_off)
    two.raw = path_device._upload(s.ring_off)
    one.c_off, one.h_off, two.r_off, two.h_off = (
        _pad(x, one.width) for x in (s.c_off, s.h_off, s.r_off, s.e_off)
    )
    one.cost = np.vstack((s.costs[:, :2], np.zeros(2, np.int64)))
    two.cost = np.vstack((s.costs[:, 2:], np.zeros(2, np.int64)))
    sites = copy.gather(x, s.draws, lambda t: t.sites)
    one.sites = sites.view(torch.int64)
    one.whole = copy.gather(x, s.draws, lambda t: t.bridge.whole).view(torch.int64)
    one.hits = copy.gather(
        x, s.picks, lambda t: t.bridge.hits, lambda t: t.bridge.hit_off[:: one.width]
    ).view(torch.int64)
    two.group = copy.gather(x, s.draws, lambda t: t.two.group, lambda t: t.two.ring_off)
    two.exposure = copy.gather(x, s.draws, lambda t: t.two.exposure).view(torch.int64)
    return sites


def _peaks(index, device):
    # Measurements remain virtual, groups and targets are always physical.
    out = torch.empty((len(index.slots.index) + 1, 96, 16), device=device, dtype=torch.float32)
    k = 0
    for x, rows in zip(index.inputs, index.slots.picks, strict=True):
        values = x.bridge.values
        for i in range(0, len(rows), 2048):
            p = rows[i : i + 2048]
            out[k : k + len(p)].copy_(torch.from_numpy(values[p]))
            k += len(p)
    out[-1].zero_()
    require(k == len(out) - 1, "wrong measurement population")
    return out


class Table(fit_routes_table.Table):
    def __init__(self, planned, *, stats=None):
        start = perf_counter()
        proof = reference()["proof"]
        require(planned.proof == proof, "unexpected training mixture")
        self.proof = proof
        self.plan = planned.plan
        self.sentinel = self.plan.sentinel
        self.cap = self.plan.cap
        self._calibration = None
        self.n_fit = proof["selected"][0]
        self.store = packed.Primary()
        self.extra = packed.Secondary()
        starts, length, back = planned.addressing
        self.cost = np.add.reduceat(planned.slots.costs, starts, axis=0, dtype=np.int64)
        self.cost = self.cost[:, :2] + self.cost[:, 2:]
        self.max_virtual = proof["max_virtual"]
        device = torch.device("cuda", torch.cuda.current_device())
        self.router = fit_routes_table.Router(starts, length, back, self.max_virtual, device)
        self.sites = _physical(planned, self.store, self.extra, device)
        self.peaks = _peaks(planned, device)
        self.groups = path_device._upload(planned.groups)
        self.targets = path_device._upload(planned.targets)
        self.native = path_device._upload(inputs.native(planned))
        self.offsets = deployment_mix.offsets(planned.inputs, (np.arange(self.n_fit), planned.slots.picks[1]))
        self.prior = path_device._upload(self.offsets.joint)
        self.transfer = path_device._upload(self.offsets.transfer)
        stamp = perf_counter()
        doc = planning.manifest()
        cols = build.source.columns(build.ROOT, doc)
        _compact(cols, planned, self.store, self.extra)
        next_stage = perf_counter()
        draws = store.virtual_draws(self.router, self.store.index)
        layout = geo.project(planned.slots, device, extension=(doc["geometry"], cols))
        self.context = geometry.Store(*layout, self.store.raw_off, self.extra.raw)
        self.context.schedule(draws, self.plan.order)
        self.neighbors = yield_reader.cache(self.peaks)
        self.exposure = internal_loss.cache(self.peaks)
        if stats is not None:
            stats.update(
                basic_s=stamp - start,
                compact_s=next_stage - stamp,
                geometry_s=perf_counter() - next_stage,
                selected_patterns=len(self.extra.tags),
                auxiliary_edges=self.context.extra,
            )

    def schedule(self):
        return self.plan.order, self.plan.valid, self.sentinel
