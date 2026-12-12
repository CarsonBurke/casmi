"""Profile full raw TRAIN loading and one no-label CUDA-graph epoch."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import torch

from casmi.inverse import path_primary
from scripts.discovery import cleavage_fit, fit_routes_table, path_throughput
from scripts.discovery.refit_model_data import require


def parity(table, args, rows):
    actual = table.calibration(args, rows)
    reference = table._calibration(args, rows, reference=True)
    results = []
    for obs, expected in zip(actual, reference, strict=True):
        for key, a, b in zip(obs._fields, obs, expected, strict=True):
            require(a.dtype == b.dtype and torch.equal(a, b), "different calibration " + key)
        require((obs.retained <= obs.parent).all().item(), "retained extra isotopes")
        # A pair of 1e-5 Da ticks plus FP32 roundoff from the three
        # measurements and the two possible heavy-label adjustments.
        owner = obs.candidate // table.store.width
        point = args[1][owner, obs.peak, :3]
        scale = point.abs().sum(1) + obs.shift
        tolerance = 1.1e-5 + 3 * torch.finfo(torch.float32).eps * scale
        error = (obs.direct.double() + obs.loss.double() - obs.precursor).abs()
        keep = obs.valid & ~obs.clipped
        require(not (keep & (error > tolerance)).any().item(), "inconsistent parent error sign")
        results.append(
            dict(
                n=int(obs.valid.sum().item()),
                labels=int((obs.retained > 0).sum().item()),
                heavy=int((obs.parent > 0).sum().item()),
                clipped=int(obs.clipped.sum().item()),
                measured_max_da=error.masked_fill(~keep, 0.0).max().item(),
            )
        )
    return results


def run(pin):
    start = perf_counter()
    stats = {}
    table = fit_routes_table.Table(pin=pin, verify=True, calibration=True, stats=stats)
    print("verified", json.dumps(stats), flush=True)
    order, _, cap = cleavage_fit.schedule(table.cost, 4, 128)
    require(cap == table.sentinel and order.shape == (4, 554, 128), "wrong FIT sampler")
    order = torch.as_tensor(order[0], device="cuda")
    net = path_primary.Reader("independent").cuda()
    dy = path_throughput.adjoint(table)
    active = order[0].clone()
    args, rows = table.batch(active, cap)
    require(not (args[0][0].overflow | args[3].batch.overflow).item(), "overfilled virtual caller")
    stats["first_batch_s"] = perf_counter() - start
    stats["calibration"] = parity(table, args, rows)
    print("calibration", stats["calibration"], flush=True)
    del args, rows

    def update():
        net.zero_grad(set_to_none=True)
        batch, selected = table.batch(active, cap)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = selected.restore(net(*batch))
        prediction.backward(dy)
        return prediction.detach(), batch[0][0].overflow | batch[3].batch.overflow

    graph, (y, bad) = path_throughput.capture(update)
    torch.cuda.synchronize()
    stats["graph_s"] = perf_counter() - start
    invalid = torch.zeros_like(bad)
    total = torch.zeros((), device="cuda")
    left, right = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    left.record()
    for ids in order.unbind():
        active.copy_(ids)
        graph.replay()
        invalid.logical_or_(bad)
        total.add_(y.sum())
    right.record()
    require(not invalid.item() and torch.isfinite(total).item(), "invalid epoch")
    require(
        all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None),
        "nonfinite gradient",
    )
    stats.update(
        epoch_ms=left.elapsed_time(right),
        step_ms=left.elapsed_time(right) / len(order),
        elapsed_s=perf_counter() - start,
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    path_throughput.run(lambda: run(args.pin))
