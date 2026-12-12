"""Time the authenticated FIT source through a full no-label gradient replay."""

from __future__ import annotations

import json
from time import perf_counter

import torch

from casmi.inverse import path_primary
from scripts.discovery import cleavage_fit, path_archive, path_device, path_throughput
from scripts.discovery.refit_model_data import digest, require


def run():
    stats = {}
    start = perf_counter()
    table = path_device.Table("fit", verify=True, stats=stats)
    print("verified", json.dumps(stats, allow_nan=False), flush=True)
    order, _, cap = cleavage_fit.schedule(table.cost, 4, 128)
    require(cap == table.sentinel and order.shape == (4, 554, 128), "different FIT sampler")
    ids = torch.as_tensor(order[0], device="cuda")
    dy = path_throughput.adjoint(table)
    net = path_primary.Reader("coupled").cuda()
    active = ids[0].clone()
    first = table.batch(active, cap)
    require(not (first[0][0].overflow | first[3].batch.overflow).item(), "invalid packed capacity")
    torch.cuda.synchronize()
    stats["first_batch_s"] = perf_counter() - start
    del first

    def update():
        return path_throughput.step(net, table, active, dy)

    _, bad = update()
    require(not bad.item(), "overflow")
    torch.cuda.synchronize()
    stats["first_gradient_s"] = perf_counter() - start
    graph, (y, bad) = path_throughput.capture(update)
    invalid = torch.zeros_like(bad)
    total = torch.zeros((), device="cuda")
    left, right = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    left.record()
    for row in ids.unbind():
        active.copy_(row)
        graph.replay()
        invalid.logical_or_(bad)
        total.add_(y.sum())
    right.record()
    require(not invalid.item() and torch.isfinite(total).item(), "invalid full-pass replay")
    require(all(torch.isfinite(v.grad).all().item() for v in net.parameters()), "nonfinite gradients")
    stats.update(
        elapsed_s=perf_counter() - start,
        epoch_ms=left.elapsed_time(right),
        step_ms=left.elapsed_time(right) / len(ids),
        physical=digest(path_device.__file__),
        archive=digest(path_archive.__file__),
        bench=digest(__file__),
    )
    return stats


if __name__ == "__main__":
    path_throughput.run(run)
