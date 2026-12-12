"""Replay a complete physical schedule with the angular AdamW chemistry update."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from casmi.inverse import angular_adam as angular
from scripts.discovery import path_device
from scripts.discovery.refit_model_data import require


def schedule(order, valid, *, profile):
    require(order.shape == valid.shape and order.ndim == 3, "mismatched owner schedule")
    shape = order.shape[:2]
    rates = angular.learning_rates(int(np.prod(shape))).reshape(shape)

    def upload(x):
        if profile:
            rest = x.shape[2:]
            x = x.reshape(-1, *rest)[:96].reshape(2, 48, *rest)
        return path_device._upload(np.ascontiguousarray(x))

    return tuple(map(upload, (order, valid, rates)))


def train(trial, table, targets, device, cap, arm, profile):
    order, live, rates = device
    torch.manual_seed(37883)
    net = trial.make(arm).cuda()
    rate = torch.zeros((), device="cuda")
    optimizer = angular.AngularAdamW(net, rate)
    ids, active = torch.empty_like(order[0, 0]), torch.empty_like(live[0, 0])
    totals = torch.zeros(len(trial.METRICS), device="cuda")
    bad = torch.zeros((), dtype=torch.bool, device="cuda")

    def update():
        optimizer.zero_grad(set_to_none=True)
        sums, overflow = trial.measure(net, arm, table, ids, cap, targets[ids], active)
        bad.logical_or_(overflow)
        (sums[0] / trial.BATCH).backward()
        optimizer.step()
        totals.add_(sums.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    times, history = [], []
    start = perf_counter()
    with torch.cuda.stream(stream):
        for epoch in range(len(order)):
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            totals.zero_()
            for b in range(order.size(1)):
                ids.copy_(order[epoch, b])
                active.copy_(live[epoch, b])
                rate.copy_(rates[epoch, b])
                if epoch == 0 and b < 4:
                    update()
                    continue
                if epoch == 0 and b == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        update()
                graph.replay()
            history.append(totals.clone())
            right.record()
            times.append((left, right))
    torch.cuda.current_stream().wait_stream(stream)
    summary = torch.stack(history).cpu().numpy()
    steps = order.shape[0] * order.shape[1]
    require(
        not bad.item()
        and np.isfinite(summary).all()
        and {int(s["step"]) for s in optimizer.state.values()} == {steps}
        and len(optimizer.state) == sum(p.requires_grad for p in net.parameters())
        and (profile or (summary[:, -1] == (targets < table.store.width).sum().item()).all()),
        "invalid steps, gradients or packed input",
    )
    report = dict(
        steps=steps,
        seconds=[a.elapsed_time(b) / 1e3 for a, b in times],
        elapsed_s=perf_counter() - start,
        columns=trial.METRICS[:-1],
        history=(summary[:, :-1] / summary[:, -1:]).tolist(),
        reached=summary[:, -1].tolist(),
        parameters=sum(p.numel() for p in net.parameters()),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    if hasattr(net, "calibration"):
        report["calibration"] = net.calibration()
    print(arm, steps, report["seconds"], report["history"][-1], flush=True)
    return {k: t.cpu() for k, t in net.state_dict().items()} if not profile else {}, report
