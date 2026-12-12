"""Exercise every real carrier and its physical restoration, with synthetic gradients."""

from __future__ import annotations

from time import perf_counter

import torch

from casmi.inverse import trajectory_site
from scripts.discovery import cleavage_fit, cross_formula_fit, path_throughput
from scripts.discovery import trajectory_site_transfer as transfer
from scripts.discovery.refit_model_data import digest, require


def run():
    start = perf_counter()
    stats = {}
    table = cross_formula_fit.training_table(stats)
    prepared = perf_counter()
    transfer.activate(table)
    stats["activate_s"] = perf_counter() - prepared
    print("verified", stats["activate_s"], table.proof, flush=True)
    stats["proof"] = table.proof
    draws = transfer.store.virtual_draws(table.router, table.store.index)
    schedule, _, cap = cleavage_fit.schedule(table.cost, 4, 128)
    order = torch.as_tensor(schedule[0], device="cuda")
    ids = order[0].clone()
    upstream = path_throughput.adjoint(table)
    net = trajectory_site.Reader("geodesic").cuda()
    for layer in (net.directed, net.arc, net.segment):
        torch.nn.init.normal_(layer.weight, std=0.03)

    def update():
        net.zero_grad(set_to_none=True)
        args, rows = table.batch(ids, cap)
        graph = transfer.context(table, rows, args)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(*args, table.neighbors[rows.ids], graph)
        result = rows.restore(y)
        result.backward(upstream)
        aligned = rows.restore(table.store.index[rows.ids])
        invalid = graph.error | args[0][0].overflow | args[3].batch.overflow
        return result.detach(), invalid | (aligned != draws[ids]).any()

    replay, (scores, failed) = path_throughput.capture(update)
    invalid = torch.zeros_like(failed)
    signal = torch.zeros((), device="cuda")
    total = torch.zeros_like(signal)
    left, right = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    left.record()
    for row in order.unbind():
        ids.copy_(row)
        replay.replay()
        invalid.logical_or_(failed)
        total.add_(scores.sum())
        signal.add_(net.graph.pass_through.weight.grad.square().sum())
    right.record()
    require(not invalid.item() and torch.isfinite(total).item(), "invalid graph projection")
    require(signal.item() > 0 and torch.isfinite(signal).item(), "star propagation missing its gradients")
    require(all(torch.isfinite(p.grad).all().item() for p in net.parameters()), "nonfinite gradient")
    stats.update(
        elapsed_s=perf_counter() - start,
        epoch_ms=left.elapsed_time(right),
        step_ms=left.elapsed_time(right) / len(order),
        signal=signal.item(),
        bench=digest(__file__),
        driver=digest(transfer.__file__),
        geometry=digest(transfer.store.__file__),
    )
    return stats


if __name__ == "__main__":
    path_throughput.run(run)
