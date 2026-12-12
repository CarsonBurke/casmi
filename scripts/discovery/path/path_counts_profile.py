"""Measure one mounted supplement and check conservation on signed owner positions."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import yield_reader
from scripts.discovery import cleavage_fit, observed_physical_resolve, path_counts_issue
from scripts.discovery import path_multiplicity_table as tables
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


@torch.no_grad()
def check(table):
    rows, _, cap = cleavage_fit.schedule(table.cost, 1, 128)
    ids = torch.as_tensor(rows[0, 0], device="cuda")
    primary, peaks, _, second = table.batch(ids, cap)
    b, k = primary[0], second.batch
    index = table.store.index[ids]
    require(not bool(b.overflow | k.overflow), "wrong budget")
    require(
        torch.equal(table.neighbors[ids], yield_reader.coincidences(peaks).bfloat16()), "changed neighbors"
    )
    ctx = table.counts.batch(index, b, k)
    x = torch.ones(len(b.cut), device="cuda")
    y = torch.ones(len(k.ring), device="cuda")
    a = torch.ones((), device="cuda")
    area = ctx.integral(x, y, a)
    unit = torch.exp(-ctx.primary).reshape(-1, 2).sum(1) * b.cut_live
    area.index_add_(0, b.candidate, unit)
    uncorrected = ctx.integral(x, y, a - 1)
    require(torch.equal(uncorrected, k.exposure.sum(1).float()), "unexpected zero-exponent census")
    # Flat slicing independently of the per-boundary lookup and reduction.
    count = table.counts
    draw = index.flatten()
    start = count.offsets[draw]
    length = count.offsets[draw + 1] - start
    owner = torch.arange(len(draw), device="cuda").repeat_interleave(length)
    head = torch.cumsum(length, 0) - length
    address = start[owner] + torch.arange(len(owner), device="cuda") - head[owner]
    mass = torch.exp(-count.log[count.codes[address].long()].double())
    distinct = torch.zeros_like(area, dtype=torch.float64).index_add_(0, owner, mass).round().float()
    torch.testing.assert_close(area, distinct, rtol=2e-6, atol=2e-5)
    return dict(
        products=len(owner), hit_labels=int(k.hit_live.sum()), max_error=float((area - distinct).abs().max())
    )


def run(role):
    if role == "raw":
        return {kind: run(kind) for kind in ("history", "prospective")}
    start = perf_counter()
    if role in path_counts_issue.ROLES:
        stats = {}
        table = tables.Table(role, verify=True, stats=stats)
        torch.cuda.synchronize()
        loaded = perf_counter() - start
        require(
            torch.equal(table.joint, torch.tensor(table.offsets.joint, device="cuda"))
            and torch.equal(table.transfer, table.prior),
            "changed offsets",
        )
        return dict(loaded=loaded, supplement=stats["supplement_s"], **check(table))
    report = {}
    for policy, virtual in observed_physical_resolve.load(role).items():
        t = perf_counter()
        table = tables.EventTable(virtual, role=role, policy=policy)
        torch.cuda.synchronize()
        elapsed = perf_counter() - t
        report[policy] = dict(loaded=elapsed, **check(table))
        del table
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*path_counts_issue.ROLES, "history", "prospective", "raw"))
    role = parser.parse_args().role
    configure()
    with usage.Scope() as scope:
        out = run(role)
    print(
        json.dumps(
            dict(
                role=role,
                checks=out,
                kernel=digest(tables.__file__),
                process=usage.process(),
                device_reserved=torch.cuda.max_memory_reserved() / 2**30,
                scope=scope.report(),
            )
        )
    )
