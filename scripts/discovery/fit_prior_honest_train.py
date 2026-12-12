"""Calibrate one receiving fold from its paired donor under the corrected search."""

from __future__ import annotations

import os
from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from scripts.discovery import fit_prior_honest_inputs as inputs
from scripts.discovery import fit_prior_train as policy
from scripts.discovery import refit_model, rel_ions, rel_reader_data, transfer_prior_lookup
from scripts.discovery.refit_model_data import require


@lru_cache(maxsize=1)
def observations(pin):
    """Only label-free, row-local projections persist across supervised calls."""
    from scripts.discovery import fit_structure_issue

    doc = inputs.read(pin)
    menu = fit_structure_issue.load_fit()
    ions = rel_ions.load_fit()
    sites, packed = inputs.features(doc, menu)
    require(
        np.array_equal(ions.owners, menu.owners)
        and np.array_equal(menu.valid, sites.index != 0)
        and ions.sha256 == doc["binding"]["ions"],
        "changed owner, candidate or measurement order",
    )
    codes = rel_reader_data.topology(sites.unique)
    for block in codes.split(65536):
        block.copy_(model.unique_codes(block))
    return SimpleNamespace(
        doc=doc,
        owners=menu.owners,
        index=sites.index,
        scores=menu.scores,
        codes=codes,
        ions=ions.values,
        valid=ions.valid,
        packed=packed,
    )


def direct(source, role, family, spec):
    pairs = np.fromfile(role, dtype="<u4").reshape(-1, 2)
    idx, part = policy.select(source.owners, pairs, family, spec)
    y = inputs.donor(source.doc, spec["donor"], source.owners[idx])
    require(inputs.data.sha(y) == spec["target"], "changed direct target binding")
    index = source.index[idx]
    require(
        np.all(y <= index.shape[1])
        and (index[np.flatnonzero(y < index.shape[1]), y[y < index.shape[1]]] > 0).all(),
        "calibration target on padding",
    )
    upload = rel_reader_data.upload
    table = SimpleNamespace(
        index=upload(index),
        live=upload(index > 0),
        scores=upload(source.scores[idx]),
        codes=source.codes,
        ions=upload(source.ions[idx]),
        valid=upload(source.valid[idx]),
        public=upload(transfer_prior_lookup.decode(source.packed[index])),
    )
    return table, upload(y.astype(np.int64)), upload(part)


def support(public, target):
    """Determine whether apparently large membership coefficients have real support."""
    flags = public[..., 6:]
    hit = target < flags.size(1)
    i = hit.nonzero().flatten()
    return dict(
        flags=list(transfer_prior_lookup.MEMBERS),
        offered=flags.sum((0, 1)).long().tolist(),
        reached=flags[i, target[hit]].sum(0).long().tolist(),
        exposed_owners=flags.amax(1).sum(0).long().tolist(),
    )


@torch.no_grad()
def train(pin, role, family, spec, fd):
    start = perf_counter()
    refit_model.configure()
    torch.cuda.reset_peak_memory_stats()
    table, y, parts = direct(observations(pin), role, family, spec)
    torch.cuda.synchronize()
    upload = perf_counter() - start
    mem, active, features, blocks = policy.crossfit(table, y, parts)
    torch.cuda.synchronize()
    crossfit = perf_counter() - start - upload
    weights, metrics = {}, {}
    for arm in policy.ARMS:
        begin = perf_counter()
        design = model.design(arm, table.scores, features, table.public)
        state, summary = model.fit(design, table.live, y, table.ions)
        cpu = {k: v.cpu() for k, v in state.items()}
        require(all(v.isfinite().all().item() for v in cpu.values()), "nonfinite donor parameter")
        weights[arm] = cpu
        metrics[arm] = dict(
            **summary, seconds=perf_counter() - begin, **{k: v.tolist() for k, v in cpu.items()}
        )
        del design, state
    weights["memory"] = dict(graph=mem.graph.cpu(), interaction=mem.interaction.cpu(), active=active.cpu())
    with os.fdopen(fd.detach(), "wb") as stream:
        torch.save(weights, stream)
        size = stream.tell()
    return dict(
        binding=spec,
        inner=blocks,
        active=len(active),
        outside=int((y == table.live.shape[1]).sum().item()),
        models=metrics,
        membership=support(table.public, y),
        weight_bytes=size,
        upload_s=upload,
        memory_s=crossfit,
        elapsed_s=perf_counter() - start,
        process=usage.process(),
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
