"""Seal a final 40469 pass on all real FIT offers, then examine the training gap."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import conditional_innovation_fit as train
from scripts.discovery import regate_innovation
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reader_fit_gap_20261212")
FIT = regate_innovation.FIT


@torch.no_grad()
def replay():
    train.refit_model.configure()
    model = train.event_fit.models(train, FIT)["scalar"]
    stats = {}
    t = train.training_table(stats)
    upstream = train.contract()["upstream"]
    require(all(t.proof[k] == v for k, v in upstream.items()), "different FIT menus")
    ids, valid, cap = train.cleavage_fit.schedule(t.cost, train.EPOCHS, train.BATCH)
    ids, valid = ids[0], valid[0]
    require(cap == t.sentinel and np.array_equal(np.sort(ids[valid]), np.arange(len(t))), "bad coverage")
    order = train.path_device._upload(ids)
    batch = torch.empty_like(order[0])
    bad = torch.zeros((), device="cuda", dtype=torch.bool)
    out = torch.empty((*order.shape, 128), device="cuda")

    def step():
        physical, rows = t.batch(batch, cap)
        args = train.parent.features(t, rows, physical)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inc = model(*args)
        bad.logical_or_(train.parent.invalid(args))
        return rows.restore(inc)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(len(order)):
            batch.copy_(order[i])
            if i < 3:
                out[i].copy_(step())
                continue
            if i == 3:
                with torch.cuda.graph(graph, stream=stream):
                    z = step()
            graph.replay()
            out[i].copy_(z)
        stop.record()
    torch.cuda.current_stream().wait_stream(stream)
    physical = torch.empty_like(t.native)
    physical[order[torch.as_tensor(valid, device="cuda")].long()] = out[torch.as_tensor(valid, device="cuda")]
    require(not bad.item() and torch.isfinite(physical).all().item(), "invalid physical scores")
    # Use the exact same normalization as training without a 70902 x 128 x 128 allocation.
    price = torch.empty_like(t.native)
    for i in range(0, len(t), 512):
        take = slice(i, i + 512)
        price[take] = model.price(t.prior[take], t.native[take], physical[take], t.groups[take])
    physical, price = physical.cpu().numpy(), price.cpu().numpy()
    live = np.isfinite(t.offsets.joint)
    require(np.array_equal(np.isfinite(price), live) and not physical[~live].any(), "off-menu scores")
    price[~live] = 0
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "scores.npz"
    with path.open("xb") as f:
        np.savez(f, physical=physical, scalar=price)
    return dict(fit=FIT, policy=upstream, program=digest(__file__), tape=digest(path),
                physical=sha(physical), scalar=sha(price), replay_s=start.elapsed_time(stop) / 1000,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                allocated_gib=torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = replay()
    report.update(scope=scope.report(), process=usage.process())
    with (ROOT / "receipt.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(ROOT / "receipt.json"), report)
