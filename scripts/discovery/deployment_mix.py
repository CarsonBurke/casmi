"""One physical training table with independent observations and shared drawing geometry.

Default training uses each nontrivial, reached FIT and supplemental owner once
per epoch. The schedule is the budget certificate. Pass its order and sentinel
to batch() unchanged. Weights are desired exposures per owner per epoch.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from casmi.inverse import cleavage_pack, cleavage_two_pack
from scripts.discovery import cleavage_base, path_reader_fit
from scripts.discovery import deployment_drawings as drawings
from scripts.discovery import deployment_mix_plan as planning
from scripts.discovery import deployment_path as path
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


class Transfer:
    """Two bounded page-locked spans. No persistent host merge and no full-tier scratch."""

    def __init__(self, device="cuda", size=32 << 20):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.buffers = torch.empty((2, size), dtype=torch.uint8, pin_memory=self.cuda)
        self.ready = [None, None]
        self.cursor = 0

    def join(self, batches, sizes):
        """Each input contains a raw column, optional row offsets and a selected row sequence."""
        first = batches[0][0]
        tail = first.shape[1:]
        count = int(sum(sizes))
        entry = int(np.prod(tail)) * first.itemsize
        dtype = torch.from_numpy(np.empty(0, first.dtype)).dtype
        capacity = self.buffers.shape[1] // entry
        require(capacity > 0, "entry exceeds staging buffer")
        out = torch.empty((count, *tail), dtype=dtype, device=self.device)
        dest = 0
        for (source, offset, rows), expected in zip(batches, sizes, strict=True):
            require(
                source.shape[1:] == tail and source.dtype == first.dtype and source.flags.c_contiguous,
                "unaligned drawing column",
            )
            limit = len(source) if offset is None else len(offset) - 1
            require(
                rows.ndim == 1
                and rows.dtype.kind in "iu"
                and (not len(rows) or (rows[0] >= 0 and rows[-1] < limit and (rows[1:] > rows[:-1]).all()))
                and (offset is None or (offset[0] == 0 and offset[-1] == len(source))),
                "invalid physical transfer axis",
            )
            if offset is None:
                bounds = None
            else:
                length = planning.lengths(offset, rows)
                bounds = planning.offsets(length)
                require(
                    bounds[-1] == expected and np.max(length, initial=0) <= capacity,
                    "oversize ragged interval",
                )
            begin = 0
            previous = dest
            while begin < len(rows):
                if bounds is None:
                    end = min(begin + capacity, len(rows))
                    size = end - begin
                else:
                    terminal = int(bounds[begin]) + capacity
                    end = int(bounds.searchsorted(terminal, side="right")) - 1
                    size = int(bounds[end] - bounds[begin])
                if size:
                    j = self.cursor % 2
                    if self.ready[j] is not None:
                        self.ready[j].synchronize()
                    buffer = self.buffers[j, : size * entry].view(dtype).reshape(size, *tail)
                    array = buffer.numpy()
                    selected = rows[begin:end]
                    if bounds is None:
                        np.take(source, selected, axis=0, out=array, mode="clip")
                    else:
                        local = bounds[begin : end + 1] - bounds[begin]
                        drawings.copy_spans(source, offset, selected, array, local, np.arange(end - begin))
                    out[dest : dest + size].copy_(buffer, non_blocking=self.cuda)
                    if self.cuda:
                        if self.ready[j] is None:
                            self.ready[j] = torch.cuda.Event()
                        self.ready[j].record(torch.cuda.current_stream(self.device))
                    self.cursor += 1
                    dest += size
                begin = end
            require(dest - previous == expected, "short merged segment")
        return out

    def gather(self, x, rows, field, span=None):
        batches = []
        sizes = []
        for item, ordinal in zip(x, rows, strict=True):
            array = field(item)
            off = span(item) if span else None
            batches.append((array, off, ordinal))
            sizes.append(len(ordinal) if off is None else int(planning.lengths(off, ordinal).sum()))
        return self.join(batches, sizes)


def roots(raw, cuts, sites):
    """Project both endpoint atoms via 64-bit words.

    The original K1 byte address cut*24 can cross 2**31 on the combined
    inventory. The K2 root kernel reads the same two endpoints via cut*3.
    """
    require(len(cuts) * 3 < 2**31 and len(sites) * 48 < 2**31, "unaddressable shared roots")
    result = torch.empty(len(cuts), dtype=torch.int64, device=sites.device)
    if len(cuts):
        error = torch.zeros((), dtype=torch.int32, device=sites.device)
        cleavage_two_pack._roots[(len(sites),)](
            raw, cuts.view(torch.int64), sites.view(torch.int64), result, error, num_warps=1
        )
        require(not error.item(), "missing physical anchor")
    return result


class Single(cleavage_pack.Store):
    """Original K1 kernels on the interned coordinates."""

    def __init__(self, inputs, slots, transfer, sites):
        self.cost = slots.costs[:, :2].copy()
        self.width = slots.index.shape[1]
        self.device = sites.device
        self.index = torch.as_tensor(slots.index, device=self.device)
        self.raw_off = torch.as_tensor(slots.cut_off, device=self.device)
        self.c_off = torch.as_tensor(slots.c_off, device=self.device)
        self.h_off = torch.as_tensor(slots.h_off, device=self.device)
        self.cuts = transfer.gather(inputs, slots.draws, lambda x: x.bridge.cuts, lambda x: x.bridge.cut_off)
        self.roots = roots(self.raw_off, self.cuts, sites).view(torch.int32).reshape(-1, 2)
        self.whole = transfer.gather(inputs, slots.draws, lambda x: x.bridge.whole)
        self.hits = transfer.gather(
            inputs, slots.picks, lambda x: x.bridge.hits, lambda x: x.bridge.hit_off[:: self.width]
        )


class Second(cleavage_two_pack.Store):
    """Original K2 kernels, with local cut labels unchanged for every individual slot."""

    def __init__(self, inputs, slots, transfer, sites, first):
        self.k1 = first
        self.width = first.width
        self.device = first.device
        self.cost = slots.costs[:, 2:].copy()
        self.r_off = torch.as_tensor(slots.r_off, device=self.device)
        self.raw = torch.as_tensor(slots.ring_off, device=self.device)
        self.h_off = torch.as_tensor(slots.e_off, device=self.device)
        ring = transfer.gather(inputs, slots.draws, lambda x: x.two.ring, lambda x: x.two.ring_off)
        self.roots = roots(self.raw, ring, sites)
        self.ring = ring.view(torch.int64)
        self.group = transfer.gather(inputs, slots.draws, lambda x: x.two.group, lambda x: x.two.ring_off)
        self.exposure = transfer.gather(inputs, slots.draws, lambda x: x.two.exposure).view(torch.int64)
        self.hits = transfer.gather(
            inputs, slots.picks, lambda x: x.two.hits, lambda x: x.two.off[:: self.width]
        ).view(torch.int64)


def offsets(inputs, picks):
    payload = ""
    for x, ix in zip(inputs, picks, strict=True):
        payload += x.offsets.menu + x.offsets.sha256 + data.sha(ix)
    pin = hashlib.sha256(payload.encode()).hexdigest()
    arrays = []
    for name in ("transfer", "joint", "transfer_miss", "joint_miss"):
        a = np.concatenate([getattr(x.offsets, name)[ix] for x, ix in zip(inputs, picks, strict=True)])
        a.flags.writeable = False
        arrays.append(a)
    return cleavage_base.Energies(pin, pin, *arrays)


class Table(path_reader_fit.Physical):
    """Resident reader for the signed FIT and supplement observations, no fitting or outcome reporting."""

    def __init__(
        self,
        path_pin,
        label_pin,
        *,
        epochs=4,
        batch=128,
        fit_weight=1.0,
        supplement_weight=1.0,
        fit_weights=None,
        supplement_weights=None,
        include_inactive=False,
    ):
        initial = planning.prepare(
            path_pin,
            label_pin,
            epochs=epochs,
            batch=batch,
            fit_weight=fit_weight,
            supplement_weight=supplement_weight,
            fit_weights=fit_weights,
            supplement_weights=supplement_weights,
            include_inactive=include_inactive,
        )
        self._materialize(initial)

    @classmethod
    def from_prepared(cls, initial):
        result = cls.__new__(cls)
        result._materialize(initial)
        return result

    def _materialize(self, initial):
        x, s = initial.inputs, initial.slots
        self.plan = initial.plan
        self.proof = dict(
            **initial.proof,
            assembler=data.digest(__file__),
            packing=[
                data.digest(m.__file__) for m in (drawings, path_reader_fit, cleavage_pack, cleavage_two_pack)
            ],
        )
        self.size = len(s.index)
        self.n_fit = len(s.picks[0])
        self.ordinals = np.concatenate(s.picks)
        self.owners = np.concatenate([item.owners[a] for item, a in zip(x, s.picks, strict=True)])
        self.composition = initial.composition
        self._costs = s.costs
        self.cost = s.costs[:, :2] + s.costs[:, 2:]
        self.cap = self.plan.cap
        self.sentinel = self.plan.sentinel
        self.offsets = offsets(x, s.picks)
        self.static_bytes = s.bytes()
        print("Mixture", self.proof, flush=True)
        transfer = Transfer()
        self.sites = transfer.gather(x, s.draws, lambda z: z.sites)
        self.store = Single(x, s, transfer, self.sites)
        self.extra = Second(x, s, transfer, self.sites, self.store)
        self.peaks = transfer.gather(x, s.picks, lambda z: z.bridge.values)
        self.targets = torch.as_tensor(initial.targets, device=self.sites.device)
        self.roles = torch.zeros(self.size, dtype=torch.int32, device=self.sites.device)
        self.roles[self.n_fit :] = 1
        self.prior = torch.tensor(self.offsets.transfer, device=self.sites.device)
        if self.proof["include_inactive"]:
            self.prior = path.training_prior(self.prior)

    def reschedule(
        self,
        *,
        epochs=4,
        batch=128,
        fit_weight=1.0,
        supplement_weight=1.0,
        fit_weights=None,
        supplement_weights=None,
    ):
        """Reweight the loaded rows without another upload. Start with uniform
        defaults if a later intervention may need previously skipped origins.
        """
        parts = []
        for i, scale, w, sel in (
            (0, fit_weight, fit_weights, slice(0, self.n_fit)),
            (1, supplement_weight, supplement_weights, slice(self.n_fit, None)),
        ):
            n = self.proof["all"][i]
            full = np.ones(n, np.float64) if w is None else np.asarray(w, np.float64)
            require(
                np.isfinite(scale)
                and scale >= 0
                and full.shape == (n,)
                and np.isfinite(full).all()
                and (full >= 0).all(),
                "invalid resampling frequency",
            )
            positions = self.ordinals[sel]
            require(len(positions) > 0 or not np.any(full * scale), "cannot restore an absent origin")
            parts.append(full[positions] * scale)
        rates = np.concatenate(parts)
        plan = planning.mixing.schedule(self._costs, self.n_fit, rates, epochs, batch)
        self.plan, self.cap, self.sentinel = plan, plan.cap, plan.sentinel
        self.proof = dict(
            self.proof,
            rates=data.sha(rates),
            epochs=epochs,
            batch=batch,
            counts=list(plan.counts),
            steps=int(plan.valid.shape[1]),
            order=data.sha(plan.order),
            valid=data.sha(plan.valid),
            useful=list(plan.useful),
            cap=list(plan.cap),
        )
        return self.schedule()

    def schedule(self):
        return self.plan.order, self.plan.valid, self.sentinel

    def __len__(self):
        return self.size
