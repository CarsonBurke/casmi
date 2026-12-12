"""Materialize a signed physical archive in one pass, preserving the reader ABI.

Each worker streams a bounded sequence of opaque bytes to private storage.
The bytes hashed are exactly the bytes transferred. No addresses are used
and no model operations are performed until all validation has succeeded.
"""

from __future__ import annotations

import warnings
from functools import partial
from time import perf_counter

import numpy as np
import torch

from casmi.inverse import cleavage_pack as k1
from casmi.inverse import cleavage_two_pack as k2
from scripts.discovery import path_archive, path_reader_fit
from scripts.discovery.refit_model_data import require


class _Bytes:
    def __init__(self, size, device):
        self.data = torch.empty(size, dtype=torch.uint8, device=device)
        self.cursor = 0

    def write(self, offset, block):
        require(self.cursor == offset, "noncontiguous physical input")
        self.cursor += len(block)
        # The worker may reuse its host bytes as soon as the copy returns.
        self.data[offset : self.cursor].copy_(torch.from_numpy(block), non_blocking=False)


def _stage(column, *, device):
    if column.path.name not in ("unique", "whole", "cuts", "ring", "group", "hits"):
        return None
    require(column.dtype == "u1", "unexpected staged payload type")
    return _Bytes(column.size, device)


def _upload(array):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.from_numpy(np.asarray(array)).to("cuda")


def _opened(data, section, column):
    opaque = data.staged[section, column]
    spec = getattr(getattr(data, section), column)
    require(
        spec.dtype == np.uint8
        and opaque.cursor == len(opaque.data) == spec.nbytes
        and opaque.data.dtype == torch.uint8,
        "incomplete staged table",
    )
    return opaque.data.view(*spec.shape)


class _Bridge(k1.Store):
    def __init__(self, data, sites, error):
        one = data.bridge
        expanded, self.cost = k1._layout(one, data.sites.unique)
        self.width = int(one.index.shape[1])
        self.device = sites.device
        self.index = _upload(one.index)
        self.raw_off = _upload(one.cut_off)
        self.c_off = _upload(expanded)
        self.h_off = _upload(one.hit_off)
        self.cuts = _opened(data, "bridge", "cuts")
        self.whole = _opened(data, "bridge", "whole")
        self.hits = _opened(data, "bridge", "hits")
        self.roots = torch.empty((len(one.cuts), 2), dtype=torch.int32, device=self.device)
        k1._roots[(len(one.whole),)](
            self.raw_off, self.cuts, sites.view(torch.int32), self.roots, error, num_warps=1
        )


class _Secondary(k2.Store):
    def __init__(self, first, data, sites, error):
        two = data.paths
        expanded, self.cost = k2._layout(first, data.bridge, two, data.sites.unique)
        self.k1 = first
        self.width = first.width
        self.device = first.device
        self.raw = _upload(two.ring_off)
        self.r_off = _upload(expanded)
        self.h_off = _upload(two.off)
        self.ring = _opened(data, "paths", "ring").view(torch.int64)
        self.group = _opened(data, "paths", "group")
        self.exposure = _upload(two.exposure).view(torch.int64)
        self.hits = _opened(data, "paths", "hits").view(torch.int64)
        self.roots = torch.empty(len(two.ring), dtype=torch.int64, device=self.device)
        k2._roots[(len(data.bridge.whole),)](
            self.raw, self.ring, sites.view(torch.int64), self.roots, error, num_warps=1
        )


def _oracle(table, data):
    ids = np.linspace(0, len(table.cost) - 1, 4, dtype=np.int32)
    sel = _upload(ids)
    c, h = map(int, table.store.cost[ids].sum(0))
    r, e = map(int, table.extra.cost[ids].sum(0))
    ref = k1.reference(data.bridge, data.sites.unique, ids, c, h)
    test = table.store.batch(sel, c, h)
    ref2 = k2.reference(data.bridge, data.paths, data.sites.unique, ids, c, r, e)
    test2 = table.extra.batch(sel, c, r, e)
    for old, new in ((ref, test), (ref2, test2)):
        for name, a, b in zip(new._fields, old, new, strict=True):
            require(a.dtype == b.dtype and torch.equal(a, b.cpu()), f"changed packed field {name}")
    require(
        np.array_equal(table.peaks[sel].cpu().numpy(), data.bridge.values[ids])
        and np.array_equal(table.prior[sel].cpu().numpy(), data.offsets.transfer[ids]),
        "different physical observations or priors",
    )


class Table(path_reader_fit.Table):
    """Same batch(), cost, sentinel, cap, proof and prior as the original table."""

    def __init__(self, role, *, verify=False, stats=None):
        if role == "historical":
            super().__init__(role)
            return
        started = perf_counter()
        device = torch.device("cuda", torch.cuda.current_device())
        data = path_archive.load(role, stage=partial(_stage, device=device), stats=stats)
        # The only call site that interprets staged bytes is after load()
        # has returned a completely validated archive.
        self.offsets = data.offsets
        self.sites = _opened(data, "sites", "unique")
        error = torch.zeros((), dtype=torch.int32, device=device)
        self.store = _Bridge(data, self.sites, error)
        self.extra = _Secondary(self.store, data, self.sites, error)
        self.prior = _upload(data.offsets.transfer)
        self.peaks = _upload(data.bridge.values)
        require(error.item() == 0, "missing atom on verified K1/K2 site axis")
        prepared = perf_counter()
        epochs = path_reader_fit.EPOCHS if role == "fit" else 1
        self.cost, self.sentinel, self.cap = path_reader_fit.budget(self.store.cost, self.extra.cost, epochs)
        self.proof = dict(
            **data.proof,
            n=len(data.bridge.index),
            width=self.store.width,
            capacity=list(self.cap),
            events=len(data.paths.hits),
        )
        ready = perf_counter()
        if verify:
            _oracle(self, data)
        if stats is not None:
            stats.update(
                staged_bytes=sum(v.cursor for v in data.staged.values()),
                prepared_s=prepared - started,
                ready_s=ready - started,
                oracle_s=perf_counter() - ready,
                proof=self.proof,
            )
