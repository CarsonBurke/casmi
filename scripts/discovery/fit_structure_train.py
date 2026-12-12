"""Matched Structure training with private sampling masks over immutable catalogue features."""

from __future__ import annotations

import os
from functools import cache
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    adaptive_fit,
    fit_projection,
    fit_structure_bank,
    rel_bank,
    rel_bank_io,
    rel_oof_train,
    rotation_fit,
)
from scripts.discovery import refit_model as base
from scripts.discovery.refit_model_data import require

BANK = "472c449a0ba29a8c94e01712fc39e4bdd4a569e979028f946c0453ad789cbb3b"
TILE = 65_536


def _addresses(active):
    """Return compact physical slots and a reverse index with -1 for never-used slots."""
    slots = np.flatnonzero(active).astype(np.int32)
    index = np.full(len(active), -1, dtype=np.int32)
    index[slots] = np.arange(len(slots), dtype=np.int32)
    return slots, index


def _cuts(slots, rows, tile):
    """Locate all stream boundaries at once, keeping billion-byte offsets off the host."""
    ends = np.minimum(np.arange(tile, rows + tile, tile, dtype=np.int32), rows)
    return np.searchsorted(slots, ends)


def _upload(source, slots):
    """One sequential feature read for both replicas. Compact on GPU into the shared cache."""
    n = len(slots)
    bits = torch.empty((n + 1, rel_bank.WIDTH), dtype=torch.uint8, device="cuda")
    bits[-1].zero_()
    position = torch.as_tensor(slots, device=bits.device)
    stage = torch.empty((2, TILE, rel_bank.WIDTH), dtype=torch.uint8, pin_memory=True)
    ready = [torch.cuda.Event(), torch.cuda.Event()]
    total, read = 0, 0.0
    # Retain the first and last selected representative of every physical tile
    # to verify the asynchronous gather against independently copied host bytes.
    sample, observed = [], []
    cuts = _cuts(slots, len(source), TILE)
    with rel_bank_io.open_readers(source) as readers:
        for i, lo in enumerate(range(0, len(source), TILE)):
            hi = min(lo + TILE, len(source))
            end = int(cuts[i])
            require(end > total, "unexpected empty physical tile")
            event = ready[i % 2]
            if i >= 2:
                event.synchronize()
            dest = stage[i % 2, : hi - lo]
            before = perf_counter()
            rel_bank_io.direct(source, readers, lo, dest.numpy())
            read += perf_counter() - before
            sample.extend((total, end - 1))
            observed.append(dest.numpy()[slots[[total, end - 1]] - lo])
            packed = dest.to(bits.device, non_blocking=True)
            event.record()
            torch.index_select(packed, 0, position[total:end] - lo, out=bits[total:end])
            total = end
    require(
        total == n and np.array_equal(bits[sample].cpu().numpy(), np.concatenate(observed)),
        "wrong packed representative",
    )
    return bits, read


@cache
def _cache():
    """Only persistent state across replicas is a public slot-to-bit lookup."""
    start = perf_counter()
    base.configure()
    bank, _ = rel_bank.open_bank()
    active = np.zeros(len(bank.bits), dtype=bool)
    for proof in fit_structure_bank.receipt(BANK)["draws"]:
        raw = fit_projection._read(
            fit_structure_bank.ROOT / f"{proof['route']}.slots", proof["files"]["slots"], 4 * proof["slots"]
        )
        active[np.frombuffer(raw, "<i4")] = True
    slots, index = _addresses(active)
    del active, raw
    bits, read = _upload(bank.bits, slots)
    print("Physical stream", len(slots), read, perf_counter() - start, flush=True)
    return bits, index, dict(cached_slots=len(slots), read_s=read, cache_s=perf_counter() - start)


def _private(table, bits, index, signature):
    """Hide all non-drawn rows, even if the other replica happened to draw them."""
    n = len(bits) - 1
    addresses = np.empty(len(table.slots) + 1, dtype=np.int32)
    addresses[:-1] = index[table.slots]
    addresses[-1] = n
    require(
        np.all((addresses >= 0) & (addresses <= n)) and np.all(np.diff(addresses) > 0),
        "incomplete physical cache",
    )
    device = bits.device
    remap = torch.as_tensor(addresses, device=device)
    maps = remap[torch.tensor(table.maps, device=device)]
    family = torch.full((n + 1,), -1, dtype=torch.long, device=device)
    family[remap[:-1]] = torch.tensor(table.family, dtype=family.dtype, device=device)
    importance = torch.zeros(n + 1, dtype=torch.float32, device=device)
    importance[remap[:-1]] = torch.tensor(table.log_weight, device=device)[family[remap[:-1]]]
    return SimpleNamespace(
        owners=table.owners,
        groups=table.groups,
        bits=bits,
        family=family,
        importance=importance,
        off=table.off,
        maps=maps,
        draws=signature,
    )


def run(i, role_path, expected, output):
    """Enter with the physical role and an optional file descriptor from the trusted parent."""
    start = perf_counter()
    proof = fit_structure_bank.receipt(BANK)["draws"][i]
    require(proof["pairs"] == expected, "wrong physical donor")
    rows = np.frombuffer(fit_projection._read(role_path, expected, 212010 * 8), "<u4").reshape(-1, 2)
    bits, index, cache_stats = _cache()
    torch.cuda.reset_peak_memory_stats()
    proposal = fit_structure_bank.read(i, BANK)
    inputs = rel_oof_train.project(fit_projection.load(), rows)
    require(
        np.array_equal(inputs.spectra.owners, proposal.owners)
        and np.array_equal(inputs.groups, proposal.groups),
        "wrong projected donor",
    )
    private = _private(proposal, bits, index, proof["files"]["maps"])
    table = rel_oof_train.Training(inputs, private)
    # The shared trainer notes its default support ID on construction. Bind
    # the actual local proposal before passing the table to the optimizer.
    table.stats.update(rotation=BANK, route=i, support=proof, **cache_stats)
    require(table.stats["without_sharing"] == proof["drawn"], "changed interaction count")
    report = dict(binding=inputs.binding, schedule=table.stats, setup_s=perf_counter() - start)
    del inputs, proposal, private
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
