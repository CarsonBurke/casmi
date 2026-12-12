"""Trace shape dependence on deterministic held-out-free numerical controls."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from scripts.discovery import observed_tail_power_issue as issue
from scripts.discovery.observed_tail_power_issue import event, trial
from scripts.discovery.refit_model_data import require

AXES = {
    "root": 0,
    "chemical": 0,
    "rate": 0,
    "context": 0,
    "first_pair": 0,
    "observation": 1,
    "event": 1,
    "receive": 1,
    "send": 1,
    "ring_root": 2,
    "product": 3,
    "mark": 3,
    "secondary": 3,
}


def args(table, ids, cap):
    table.cap = table.sentinel = cap
    return trial.train.Physical.batch(table, torch.as_tensor(ids, device="cuda"), cap)


def capture(net, table, ids, cap, slot, shared=None):
    """Capture the same physical row, at each layer, in two ambient shapes."""
    start = table.cost[ids[:slot]].sum(0)
    size = table.cost[ids[slot]]
    items = {}
    call = Counter()

    def after(name, module, x, y):
        ordinal = call[name]
        call[name] += 1
        key = f"{name}.{ordinal}"
        if name.startswith("exposure."):
            a, b = slot * 96, (slot + 1) * 96
        else:
            axis = AXES[name] if name != "propensity" else 2 * ordinal
            scale = 2 if axis in (0, 2) else 1
            a = start[axis] * scale
            b = a + size[axis] * scale

        def keep(values):
            if shared is not None and name in {"event", "receive"} and values.ndim == 3:
                values = values[:, 0]
            return values.reshape(-1, values.shape[-1])[a:b].contiguous().clone()

        items[key] = (module, list(x[0].shape), keep(x[0]), keep(y))

    handles = [
        m.register_forward_hook(partial(after, name))
        for name, m in net.named_modules()
        if isinstance(m, torch.nn.Linear)
    ]
    try:
        output = (
            net(*args(table, ids, cap))[slot].float()
            if shared is None
            else table.run(net, shared)[0][0, slot].float()
        )
    finally:
        for h in handles:
            h.remove()
    return output, items


def drift(x, y):
    require(x.shape == y.shape, "wrong owner trace geometry")
    if not x.numel():
        return 0, 0.0
    return int(torch.count_nonzero(x != y)), float((x.float() - y.float()).abs().max())


def probe(module, x, ref, changed, shapes):
    rows = len(x)
    w = module.weight.bfloat16()
    bias = module.bias.bfloat16() if module.bias is not None else None
    with torch.autocast("cuda", enabled=False):
        src = x.bfloat16().float()
        if bias is not None:
            fused = F.linear(src, w.float(), bias.float()).bfloat16()
            split = F.linear(src, w.float()).bfloat16() + bias
            print(
                "bias",
                drift(ref, fused),
                drift(changed, fused),
                drift(ref, split),
                drift(changed, split),
                flush=True,
            )
    dims = sorted(
        set(
            [
                *shapes,
                1024,
                2048,
                3072,
                4096,
                6144,
                8192,
                12288,
                16384,
                24576,
                32768,
                49152,
                65536,
                98304,
                131072,
                262144,
                524288,
            ]
        )
    )
    block = x.new_zeros((max(dims), x.shape[-1]))
    block[:rows].copy_(x)
    trace = {}
    for n in dims:
        if n < rows:
            continue
        y = module(block[:n])[:rows]
        trace[n] = (drift(ref, y)[0], drift(changed, y)[0])
    print("shapes", trace, flush=True)


@torch.no_grad()
def trace(history=False):
    require(os.environ["CUBLAS_WORKSPACE_CONFIG"] == issue.WORKSPACE, "wrong workspace")
    run = event.trial(issue.RUN)
    signed, _ = issue.direct.load(run, issue.FIT, issue.BASELINE)
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    net = event.event_fit.models(run.TRAIN, issue.FIT)["independent"]
    role = "history" if history else "prospective"
    old = signed[role]["products"][event.arms(run).index("independent")]
    v = issue.resolve.load(role)["products"]
    two = issue.dual.load(role, "products", bridge=v)
    if history:
        owners = np.arange(len(v.index), dtype=np.int32)
    else:
        owners = issue.sample(issue.pages.load(role, v, two), len(v.index))
    table = trial.Table(*issue.control(v, two, False))
    if history:
        table.prepare(net)
    forward = trial.train
    cost, _, cap = forward.budget(table.cost[:, :2], table.cost[:, 2:], 1)
    native, valid, _ = event.cleavage_fit.schedule(cost, 1, forward.BATCH)
    worst = (-1, None, None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for b in trial.schedule(table.cost, table.origin, owners):
            y = net(*args(table, b.ids, b.cap)).cpu().numpy()
            merged = table.run(net, b)[0][0].cpu().numpy()
            address = v.position[b.ids]
            ref = old.ravel()[np.maximum(address, 0)]
            residual = np.where(address >= 0, np.abs(y - ref), 0)
            delta = np.where(address >= 0, np.abs(merged - y), 0)
            print(
                "shape",
                len(b.ids),
                b.cap,
                "raw",
                residual.max(),
                np.count_nonzero(residual),
                "shared",
                delta.max(),
                np.count_nonzero(delta),
                flush=True,
            )
            discrepancy = (
                np.where(address >= 0, np.abs(merged - ref), 0) if history else np.maximum(residual, delta)
            )
            if discrepancy.max() > worst[0]:
                worst = (discrepancy.max(), b, np.unravel_index(np.argmax(discrepancy), residual.shape)[0])
        _, b, j = worst
        q = b.ids[j]
        i, k = np.argwhere((native[0] == q) & valid[0])[0]
        x, left = capture(net, table, native[0, i], cap, k)
        y, right = capture(net, table, b.ids, b.cap, j, b if history else None)
        visible = v.position[q] >= 0
        expected = old.ravel()[v.position[q, visible]]
        print(
            "owner",
            q,
            "shapes",
            cap,
            b.cap,
            "ref",
            np.abs(x.cpu().numpy()[visible] - expected).max(),
            "second",
            drift(x, y),
            flush=True,
        )
        require(set(right) <= set(left), "unknown path")
        for name, (layer, shape, a, o) in left.items():
            if name not in right:
                continue
            _, shape2, d, u = right[name]
            inputs = drift(a, d)
            outputs = drift(o, u)
            print(name, shape, shape2, inputs, outputs, flush=True)
            if not inputs[0] and outputs[0]:
                probe(layer, a, o, u, [int(np.prod(s[:-1])) for s in (shape, shape2)])
    print("peak", torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    with usage.Scope() as scope:
        parser = argparse.ArgumentParser()
        parser.add_argument("--history", action="store_true")
        trace(parser.parse_args().history)
    print(usage.process(), scope.report())
