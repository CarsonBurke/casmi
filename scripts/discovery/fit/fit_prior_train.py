"""Fit a graph residual only on the Structure teacher's excluded donor families."""

from __future__ import annotations

import os
from functools import cache
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from scripts.discovery import (
    fit_projection,
    rel_ions,
    rel_issue,
    rel_reader_data,
    rel_site_inputs,
    transfer_fit,
    transfer_prior,
    transfer_prior_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("transfer", "joint")


def partition(family):
    """Balance by total owner count while keeping a whole family on one side."""
    require(family.ndim == 1 and family.dtype.kind in "iu" and (family >= 0).all(), "invalid families")
    _, index, n = np.unique(family, return_inverse=True, return_counts=True)
    require(len(n) >= 2, "need two disjoint donor families")
    load = [0, 0]
    assigned = np.empty(len(n), np.uint8)
    for k in np.argsort(-n, kind="stable"):
        side = int(load[0] > load[1])
        assigned[k] = side
        load[side] += int(n[k])
    return assigned[index.ravel()]


def select(owners, role, family, expected):
    """Strictly the declared direct training owners, before computing any moments."""
    require(
        role.dtype == np.uint32
        and role.ndim == 2
        and role.shape[1] == 2
        and len(role)
        and (role[1:, 0] > role[:-1, 0]).all()
        and data.sha(role) == expected["pairs"],
        "different donor acquisitions",
    )
    ids = np.unique(role[:, 1])
    idx = np.searchsorted(owners, ids)
    require(
        (idx < len(owners)).all()
        and np.array_equal(owners[idx], ids)
        and data.sha(ids) == expected["owners"]
        and data.sha(family) == expected["family"]
        and family.shape == ids.shape
        and len(ids) == expected["n"],
        "wrong calibration owners or families",
    )
    parts = partition(family)
    require(data.sha(parts) == expected["partition"], "changed inner partitions")
    return idx, parts


@cache
def _inputs():
    """Share verified read-only source bytes and fixed graph codes, never learned state."""
    menu = rel_issue.load_fit()
    ions = rel_ions.load_fit()
    sites = rel_site_inputs.load("fit")
    rel_reader_data.check("fit", menu, ions, sites)
    public = transfer_prior.load("fit")
    require(
        menu.sha256 == public.menu
        and public.sha256 == transfer_prior_release.FIT
        and data.sha(menu.owners) == fit_projection.OWNERS_SHA
        and public.values.shape[:2] == menu.sid.shape,
        "different observation axis",
    )
    codes = rel_reader_data.topology(sites.unique)
    for block in codes.split(65536):
        block.copy_(model.unique_codes(block))
    return SimpleNamespace(
        owners=menu.owners,
        ions=ions.values,
        valid=ions.valid,
        index=sites.index,
        scores=menu.scores,
        public=public.values,
        codes=codes,
    )


def donor(source, idx):
    fields = {
        k: rel_reader_data.upload(getattr(source, k)[idx])
        for k in ("index", "scores", "ions", "valid", "public")
    }
    table = SimpleNamespace(**fields, codes=source.codes, live=fields["index"] != 0)
    file = transfer_fit.TARGET
    require(not file.is_symlink() and data.digest(file) == transfer_fit.TARGET_SHA, "wrong FIT target tape")
    target = np.memmap(file, dtype=np.uint8, mode="r")
    require(target.shape == source.owners.shape, "changed target count")
    y = rel_reader_data.upload(target[idx].astype(np.int64))
    k = table.live.shape[1]
    require(
        (y <= k).all().item()
        and torch.cat((table.live, torch.ones_like(table.live[:, :1])), 1).gather(1, y[:, None]).all().item(),
        "calibration target on padding",
    )
    return table, y


def crossfit(table, targets, part):
    """Each family receives information from the other donor partition only.

    Keep a separate active vocabulary in each direction, including when normalizing
    query ion cells. The complete donor memory recombines disjoint sufficient statistics.
    """
    require(
        part.shape == targets.shape == (len(table.ions),) and ((part == 0) | (part == 1)).all().item(),
        "invalid inner assignment",
    )
    cells = model.ion_cells(table.ions, table.valid)
    features = table.scores.new_empty((*table.live.shape, 32))
    pieces = []
    reports = []
    for source in range(2):
        ids = (part == source).nonzero().flatten()
        other = (part != source).nonzero().flatten()
        require(len(ids) > 0 and len(other) > 0, "empty inner complement")
        active = (cells[ids].amax(0) > 0).nonzero().flatten()
        require(len(active) > 0, "donor has no ion observations")
        local = cells.index_select(1, active)
        summary = transfer_fit.accumulate(table, ids, local, targets)
        transfer_fit.apply(table, other, local, model.memory(summary), features)
        pieces.append((active, summary))
        reports.append(dict(donor=source, rows=len(ids), calibration=len(other), active=len(active)))
    active = torch.unique(torch.cat([a for a, _ in pieces]), sorted=True)
    total = pieces[0][1].conditional.new_zeros((len(active), pieces[0][1].conditional.shape[1]))
    for axis, m in pieces:
        addr = torch.searchsorted(active, axis)
        total[addr] += m.conditional
    merged = model.Moments(pieces[0][1].graph + pieces[1][1].graph, total)
    return model.memory(merged), active, features, reports


@torch.no_grad()
def run(role, family, expected, fd=None):
    start = perf_counter()
    transfer_fit.base.configure()
    torch.cuda.reset_peak_memory_stats()
    source = _inputs()
    pairs = np.fromfile(role, dtype="<u4").reshape(-1, 2)
    idx, parts = select(source.owners, pairs, family, expected)
    table, y = donor(source, idx)
    upload = perf_counter() - start
    mem, active, features, blocks = crossfit(table, y, rel_reader_data.upload(parts))
    torch.cuda.synchronize()
    memory_s = perf_counter() - start - upload
    weights = {}
    stats = {}
    for arm in ARMS:
        begin = perf_counter()
        design = model.design(arm, table.scores, features, table.public)
        state, summary = model.fit(design, table.live, y, table.ions)
        cpu = {k: v.cpu() for k, v in state.items()}
        require(all(torch.isfinite(v).all().item() for v in cpu.values()), "invalid conditional fit")
        weights[arm] = cpu
        stats[arm] = dict(
            **summary,
            seconds=perf_counter() - begin,
            coeff=cpu["coeff"].tolist(),
            outside=cpu["outside"].tolist(),
        )
        del design, state
    weights["memory"] = dict(graph=mem.graph.cpu(), interaction=mem.interaction.cpu(), active=active.cpu())
    report = dict(
        binding=expected,
        inner=blocks,
        active=len(active),
        outside=int((y == table.live.shape[1]).sum().item()),
        models=stats,
        upload_s=upload,
        memory_s=memory_s,
    )
    if fd is not None:
        with os.fdopen(fd.detach(), "wb") as stream:
            torch.save(weights, stream)
            report["weight_bytes"] = stream.tell()
    report.update(
        elapsed_s=perf_counter() - start,
        process=usage.process(),
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    return report
