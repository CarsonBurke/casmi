"""Cross-fit Structure on physical subsets of the FIT-only projection.

The child process shares only the fixed catalogue between calls. Recompute
both the owner moments and the complete optimizer trajectory for each role.
"""

from __future__ import annotations

import os
from functools import cache
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    adaptive_fit,
    fit_projection,
    isomer_fit,
    isomer_support,
    rotation_fit,
    rotation_inputs,
    rotation_support,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def project(inputs, role):
    """Select complete owners and all of their scans before any derived quantities."""
    x = inputs.spectra.for_fit(role)
    ids = np.searchsorted(inputs.spectra.owners, x.owners)
    require(
        len(ids) < len(inputs.bits) and np.array_equal(inputs.spectra.owners[ids], x.owners),
        "expected a proper physical complement",
    )
    bits, groups = inputs.bits[ids], inputs.groups[ids]
    return data.Inputs(
        x,
        bits,
        groups,
        dict(
            owners=data.sha(x.owners),
            pairs=data.sha(role),
            bits=data.sha(bits),
            groups=data.sha(groups),
            n=len(ids),
            scans=len(role),
            formulas=len(np.unique(groups)),
        ),
    )


def schedule(groups, off):
    """Retain global formula IDs so the original draws address the same physical rows."""
    ids, live = data.grouped_batches(groups, base.EPOCHS, chunk=isomer_fit.CHUNK)
    require(
        np.array_equal(
            np.sort(ids[:, live], axis=1), np.broadcast_to(np.arange(len(groups)), (base.EPOCHS, len(groups)))
        ),
        "owner count differs from one per pass",
    )
    neg, stats = isomer_fit.alternative_schedule(groups, ids, live, off)
    count = np.count_nonzero(neg != off[-1], axis=2)
    widths = isomer_fit.widths(count)
    require((widths >= count).all() and widths.max() == neg.shape[-1], "truncated alternatives")
    stats.update(
        bucket_sizes=np.unique(widths).tolist(),
        bucket_sha=data.sha(widths),
        bucket_padding=float(1 - count.sum() / widths.sum()),
    )
    return ids, live, neg, widths, stats


class Alternatives:
    """One authenticated device upload, no spectra, target bits or fitted quantities."""

    def __init__(self):
        base.configure()
        bank = isomer_support.load()
        rotation = rotation_support.load(bank)
        mapping, tail = rotation_support.address_maps(bank, rotation.order)
        self.draws = data.sha(mapping)
        self.maps = torch.as_tensor(mapping, device="cuda")
        self.off = bank.off
        self.owners = bank.owners
        self.groups = bank.group
        counts = np.diff(self.off)
        first = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        require(len(first) == len(bank.bits) and len(tail) == len(rotation.bits), "wrong support length")
        self.family = torch.as_tensor(np.r_[first, tail, -1], dtype=torch.long, device="cuda")
        self.importance = torch.tensor(bank.log_weight, device="cuda")[self.family]
        self.importance[-1] = 0
        self.bits = torch.empty(
            (len(rotation.order) + 1, isomer_support.WIDTH), dtype=torch.uint8, device="cuda"
        )
        n = len(bank.bits)
        rotation_inputs._upload(self.bits[:n], bank.bits)
        rotation_inputs._upload(self.bits[n:-1], rotation.bits)
        self.bits[-1].zero_()


@cache
def _alternatives():
    return Alternatives()


class Training(rotation_inputs.Training):
    """Build the same training interface without computing a prior over withheld positives."""

    def __init__(self, inputs, fixed):
        ids = np.searchsorted(fixed.owners, inputs.spectra.owners)
        require(
            np.array_equal(fixed.owners[ids], inputs.spectra.owners)
            and np.array_equal(fixed.groups[ids], inputs.groups),
            "wrong global group axis",
        )
        self.bits, self.family, self.importance = fixed.bits, fixed.family, fixed.importance
        self.owners = data.Device(inputs)
        self.prior = self.owners.prior()
        ids, live, neg, self.widths, self.stats = schedule(inputs.groups, fixed.off)
        self.stats.update(
            rotation=rotation_support.RECEIPT_SHA,
            rotation_schedule=fixed.draws,
            prior=data.sha(self.prior.cpu().numpy()),
        )
        self.lr = torch.as_tensor(
            base.learning_rates(base.EPOCHS * len(live)).reshape(ids.shape[:2]), device="cuda"
        )
        self.rows = torch.as_tensor(ids, device="cuda")
        self.live = torch.as_tensor(live, device="cuda")
        self.neg = rotation_inputs.remap(torch.as_tensor(neg, device="cuda"), fixed.maps).long()


def run(role_path, expected, output):
    """Only the physical parent can supply an output file descriptor. Profiling has none."""
    start = perf_counter()
    raw = role_path.read_bytes()
    require(data.sha(np.frombuffer(raw, np.uint8)) == expected, "changed role in worker")
    rows = np.frombuffer(raw, "<u4").reshape(-1, 2)
    fixed = _alternatives()
    torch.cuda.reset_peak_memory_stats()
    inputs = project(fit_projection.load(), rows)
    table = Training(inputs, fixed)
    report = dict(binding=inputs.binding, schedule=table.stats, setup_s=perf_counter() - start)
    del inputs
    profile = output is None
    if profile:
        rotation_fit.check_addresses(table)
    model, stats = adaptive_fit.optimize("structure", table, None, 2 if profile else base.EPOCHS)
    if not profile:
        with os.fdopen(output.detach(), "wb") as stream:
            require(stream.tell() == 0, "expected empty weights")
            torch.save({"structure": {k: v.cpu() for k, v in model.state_dict().items()}}, stream)
            report["weight_bytes"] = stream.tell()
    return dict(
        report,
        **stats,
        elapsed_s=perf_counter() - start,
        worker=usage.process(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
