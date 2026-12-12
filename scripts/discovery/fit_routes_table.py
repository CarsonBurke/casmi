"""CUDA-graph-ready path inputs on complete cross-formula FIT menus.

Schedule and train on physical owners. For each batch expand only those
owners to the signed K1 carrier profiles. Restore every physical offer
before applying any cross-offer competition, loss or decision. Padding
uses a dedicated empty virtual row and contributes no derivative.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import partial
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from scripts.discovery import cleavage_fit, path_device, path_reader_fit
from scripts.discovery import fit_routes_two as release
from scripts.discovery.refit_model_data import require


def addresses(v):
    """Build the inverse permutation and verify every real slot exactly once."""
    real = v.source.index
    n, width = real.shape
    count = len(v.index)
    require(
        count >= n > 0
        and width > 0
        and v.owner.shape == (count,)
        and v.owner.dtype == v.position.dtype == np.int32
        and v.position.shape == v.index.shape == (count, width)
        and v.owner[0] == 0
        and v.owner[-1] == n - 1
        and np.all(np.diff(v.owner).astype(np.uint32) <= 1)
        and v.index.size < 2**31,
        "crossed virtual owner groups",
    )
    starts = np.flatnonzero(np.r_[True, v.owner[1:] != v.owner[:-1]]).astype(np.int32)
    lengths = np.diff(np.r_[starts, np.int32(count)])
    back = np.full(real.shape, -1, np.int32)
    assigned = 0
    for i in range(0, count, 4096):
        sel = slice(i, i + 4096)
        pos = v.position[sel]
        valid = pos >= 0
        q, k = np.nonzero(valid)
        target = pos[q, k]
        own = v.owner[q + i]
        require(
            np.all(pos >= -1)
            and np.array_equal(valid, v.index[sel] != 0)
            and np.array_equal(target // width, own)
            and np.array_equal(real.ravel()[target], v.index[sel][q, k]),
            "wrong physical virtual projection",
        )
        back.ravel()[target] = (q + i - starts[own]) * width + k
        assigned += len(target)
    require(
        assigned == np.count_nonzero(real) and np.array_equal(real != 0, back >= 0),
        "incomplete or duplicated physical projection",
    )
    return starts, lengths, back


def budget(one, two, starts, lengths, epochs, batch):
    """Compute the exact maximum of each span under the physical schedule."""
    require(
        one.shape == two.shape == (int(lengths.sum()), 2)
        and np.all(lengths > 0)
        and batch > 0
        and epochs > 0,
        "wrong path schedule",
    )
    a = np.add.reduceat(one, starts, axis=0, dtype=np.int64)
    b = np.add.reduceat(two, starts, axis=0, dtype=np.int64)
    cost = a + b
    ids, _, sentinel = cleavage_fit.schedule(cost, epochs, batch)
    sizes = np.concatenate((a, b), axis=1)[ids].sum(2)
    cap = tuple(max(256, (int(c) + 255) // 256 * 256) for c in sizes.max((0, 1)))
    maximum = int(lengths[ids].sum(2).max())
    return cost, sentinel, cap, maximum


class Rows(NamedTuple):
    ids: torch.Tensor
    address: torch.Tensor
    valid: torch.Tensor
    overflow: torch.Tensor

    def restore(self, logits):
        """Restore the last two axes to physical order. Real padding is exactly zero."""
        require(
            logits.ndim >= 2 and logits.shape[-2:] == (len(self.ids), self.valid.size(1)),
            "wrong virtual logits",
        )
        values = logits.flatten(-2).index_select(-1, self.address.flatten())
        output = values.reshape(*logits.shape[:-2], *self.valid.shape)
        return torch.where(self.valid, output, 0.0)


class Router:
    """Map physical indices to a bounded ragged expansion without host sync."""

    def __init__(self, starts, lengths, back, maximum, device):
        self.start, self.length, self.back = (
            torch.as_tensor(x, device=device) for x in (starts, lengths, back)
        )
        self.order = torch.arange(maximum, dtype=torch.int32, device=device)
        self.pad = int(lengths.sum())

    def __call__(self, ids):
        require(
            ids.ndim == 1 and len(ids) > 0 and ids.dtype == torch.int32 and ids.device == self.start.device,
            "expected int32 owner ids on the path store",
        )
        real = ids.clamp(0, len(self.start) - 1)
        n = self.length.index_select(0, real)
        end = n.cumsum(0, dtype=torch.int32)
        first = end - n
        where = torch.searchsorted(end, self.order, right=True, out_int32=True).clamp_max(len(ids) - 1)
        offset = self.start.index_select(0, real) - first
        active = self.order < end[-1]
        seq = torch.where(active, offset.index_select(0, where) + self.order, self.pad)
        local = self.back.index_select(0, real)
        address = first[:, None] * local.size(1) + local
        overflow = (end[-1] > len(self.order)) | (real != ids).any()
        valid = (local >= 0) & ~overflow
        return Rows(seq, torch.where(valid, address, 0), valid, overflow)


def padded(data):
    """Add a terminal empty CSR row without copying a single incidence payload."""
    bridge = data.bridge
    width = bridge.index.shape[1]

    def offsets(off):
        return np.r_[off, np.full(width, off[-1], np.int32)]

    first = replace(
        bridge,
        index=np.vstack((bridge.index, np.zeros(width, np.int32))),
        hit_off=offsets(bridge.hit_off),
    )
    second = replace(data.paths, off=offsets(data.paths.off))
    return replace(data, bridge=first, paths=second)


def _stage(column, *, device, calibration):
    if calibration and column.path.name == "isotope":
        require(column.dtype == "u1", "changed isotope type")
        return path_device._Bytes(column.size, device)
    return path_device._stage(column, device=device)


def _peaks(x, device):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        values = torch.empty((len(x) + 1, *x.shape[1:]), dtype=torch.float32, device=device)
        values[:-1].copy_(torch.from_numpy(np.asarray(x)))
    values[-1].zero_()
    return values


def _verify(table, data, starts, lengths):
    """Check representative virtual and terminal packed rows against CPU semantics."""
    pos = np.argmax(lengths)
    owners = np.array([0, pos, len(lengths) - 1], np.int32)
    ids = np.r_[starts[owners], starts[pos] + lengths[pos] - 1, np.int32(len(data.bridge.index) - 1)]
    ids = ids.astype(np.int32)
    c, h = map(int, table.store.cost[ids].sum(0))
    r, e = map(int, table.extra.cost[ids].sum(0))
    c, h, r, e = (max(1, x) for x in (c, h, r, e))
    dev = path_device._upload(ids)
    observed = (table.store.batch(dev, c, h), table.extra.batch(dev, c, r, e))
    reference = (
        path_device.k1.reference(data.bridge, data.sites.unique, ids, c, h),
        path_device.k2.reference(data.bridge, data.paths, data.sites.unique, ids, c, r, e),
    )
    for batch, expected in zip(observed, reference, strict=True):
        for name, a, b in zip(batch._fields, batch, expected, strict=True):
            require(a.dtype == b.dtype and torch.equal(a.cpu(), b), "virtual K1/K2 mismatch " + name)
    require(
        np.array_equal(table.peaks[dev[:-1]].cpu().numpy(), data.bridge.values[ids[:-1]])
        and not table.peaks[-1].any().item(),
        "different physical peaks",
    )


class Table(path_reader_fit.Physical):
    """Use cleavage_fit.schedule(cost,epochs,batch) and call batch(real_ids,sentinel)."""

    def __init__(
        self,
        role="fit",
        *,
        pin,
        arm="transfer",
        epochs=path_reader_fit.EPOCHS,
        batch=path_reader_fit.BATCH,
        calibration=False,
        verify=False,
        stats=None,
    ):
        require(role == "fit" and arm in ("transfer", "joint"), "wrong FIT path arm")
        begin = perf_counter()
        device = torch.device("cuda", torch.cuda.current_device())
        stage = partial(_stage, device=device, calibration=calibration)
        src = release.archive(pin, stage=stage, stats=stats)
        starts, lengths, back = addresses(src.bridge)
        data = padded(src)
        self.sites = path_device._opened(data, "sites", "unique")
        error = torch.zeros((), dtype=torch.int32, device=device)
        self.store = path_device._Bridge(data, self.sites, error)
        self.extra = path_device._Secondary(self.store, data, self.sites, error)
        self.offsets = src.offsets
        self.prior = path_device._upload(getattr(self.offsets, arm))
        self.peaks = _peaks(src.bridge.values, device)
        require(error.item() == 0, "FIT K1/K2 refers to a missing atom")
        self.cost, self.sentinel, self.cap, self.max_virtual = budget(
            self.store.cost[:-1], self.extra.cost[:-1], starts, lengths, epochs, batch
        )
        self.router = Router(starts, lengths, back, self.max_virtual, device)
        self._calibration = None
        if calibration:
            from scripts.discovery.fit_routes_calibration import Store

            self._calibration = Store.staged(src, self.store, self.extra)
        self.proof = dict(
            **src.proof,
            n=len(lengths),
            width=self.store.width,
            capacity=list(self.cap),
            events=len(src.paths.hits),
            virtual=len(src.bridge.index),
            max_virtual=self.max_virtual,
            arm=arm,
            calibration=calibration,
        )
        prepared = perf_counter()
        if verify:
            _verify(self, data, starts, lengths)
        if stats is not None:
            stats.update(
                staged_bytes=sum(v.cursor for v in data.staged.values()),
                ready_s=prepared - begin,
                oracle_s=perf_counter() - prepared,
                proof=self.proof,
            )

    def __len__(self):
        return len(self.cost)

    def batch(self, ids, capacity):
        rows = self.router(ids)
        args = super().batch(rows.ids, capacity)
        args[0][0].overflow.logical_or_(rows.overflow)
        return args, rows

    def calibration(self, args, rows):
        require(self._calibration is not None, "initialize with calibration=True")
        return self._calibration(args, rows)
