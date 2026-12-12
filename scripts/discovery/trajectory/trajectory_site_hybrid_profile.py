"""Exact mixed placement and context checks, then no-update cooperative adjoints."""

from __future__ import annotations

from time import perf_counter

import torch

from casmi.inverse import trajectory_ladder
from scripts.discovery import cooperative_cleavage_fit as reader
from scripts.discovery import path_context_deploy, path_throughput
from scripts.discovery import trajectory_site_hybrid as mixed
from scripts.discovery.refit_model_data import digest, require


def check_context(table, ids):
    x, rows = table.batch(ids, table.sentinel)
    b = x[0][0]
    actual = table.ladder(rows.ids, b)
    ladder = table.ladder
    direct = trajectory_ladder.gather(rows.ids, ladder.width, b, ladder.c_off, ladder.alias, ladder.moments)
    require(torch.equal(actual, direct), "different neutral moments")
    require(
        torch.equal(table.primary(rows.ids, b), table.primary.reference(rows.ids, b)),
        "different primary counts",
    )
    require(not (x[0][0].overflow | x[3].batch.overflow).item(), "invalid mixture")
    return int(b.cut_live.sum().item())


def profile():
    start = perf_counter()
    block = mixed.prepare()
    stats = dict(prepare_s=perf_counter() - start)
    print("plan", stats, flush=True)
    table = mixed.Table(block, stats=stats)
    print("resident", stats, torch.cuda.memory_allocated() / 2**30, flush=True)
    check = mixed.oracle.original(block, table)
    reference = mixed.reference()["checks"]
    for x, y in zip(check, reference, strict=True):
        for channel in ("k1", "k2"):
            for key, digest_value in y[channel].items():
                require(x[channel][key] == digest_value, f"mismatch {channel} {key}")
        require(x == y, "different signed native audit")
    stats["checks"] = [item["counts"] for item in check]
    print("verified", stats["checks"], perf_counter() - start, flush=True)
    path_context_deploy.attach(table, block, stats=stats)
    del block
    order, _, cap = table.schedule()
    ids = torch.as_tensor(order[0, :96], device="cuda")
    active = ids[0].clone()
    stats["verified_cuts"] = sum(check_context(table, row) for row in ids[:4])
    stats["resident_gib"] = torch.cuda.memory_allocated() / 2**30
    stats["load_s"] = perf_counter() - start
    print("context", stats, flush=True)
    draws = mixed.store.virtual_draws(table.router, table.store.index)
    upstream = path_throughput.adjoint(table)
    net = reader.make("affinity").cuda()
    for layer in (net.directed, net.arc, net.segment):
        torch.nn.init.normal_(layer.weight, std=0.03)

    def update():
        net.zero_grad(set_to_none=True)
        physical, rows = table.batch(active, cap)
        args = reader.features(table, rows, physical)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score = net(*args)
        result = rows.restore(score)
        result.backward(upstream)
        aligned = rows.restore(table.store.index[rows.ids])
        return result.detach(), reader.invalid(args) | (aligned != draws[active]).any()

    graph, (result, error) = path_throughput.capture(update)
    invalid = torch.zeros_like(error)
    signal = torch.zeros((), device="cuda")
    total = torch.zeros_like(signal)
    first, last = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    first.record()
    for row in ids.unbind():
        active.copy_(row)
        graph.replay()
        invalid.logical_or_(error)
        total.add_(result.sum())
        signal.add_(net.graph.pass_through.weight.grad.square().sum())
    last.record()
    require(not invalid.item() and torch.isfinite(total).item(), "invalid mixed replay")
    require(signal.item() > 0 and torch.isfinite(signal).item(), "missing directed adjoints")
    require(
        all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in net.parameters()),
        "missing or nonfinite gradient",
    )
    stats.update(
        elapsed_s=perf_counter() - start,
        step_ms=first.elapsed_time(last) / len(ids),
        signal=signal.item(),
        driver=digest(mixed.__file__),
        kernels=digest(mixed.packed.__file__),
        profile_mixed=digest(__file__),
        context=path_context_deploy.PIN,
    )
    return stats


if __name__ == "__main__":
    path_throughput.run(profile)
