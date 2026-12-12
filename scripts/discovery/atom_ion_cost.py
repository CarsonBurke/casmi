"""Identify limiting GPU kernels in the warmed, captured atom-ion step."""

import json

import torch
from torch.profiler import ProfilerActivity, profile

from casmi import usage
from scripts.discovery import atom_ion_train as train


def run():
    train.refit_model.configure()
    torch.manual_seed(37883)
    fit = train.Fit()
    print(fit.epoch(12), flush=True)
    # Replay a real matching batch at the most common length. Restoration is unnecessary as
    # no checkpoint, selection decision or training result leaves this profiler.
    width = 24
    size = fit.graph.lengths(fit.slots.flatten()).max().item()
    if size > width:
        candidates = train.draw(fit.rows, fit.target, fit.price, fit.groups, fit.valid)
        lengths = fit.graph.lengths(candidates.flatten()).view_as(candidates).amax(1)
        idx = torch.nonzero(lengths <= width).flatten()[: train.BATCH]
        fit.ids.copy_(fit.rows[idx])
        fit.slots.copy_(candidates[idx])
    graph = fit.graphs[width]
    graph.replay()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()
    rows = sorted(prof.key_averages(), key=lambda r: -r.self_device_time_total)
    print("per update us", sum(r.self_device_time_total for r in rows) / 4)
    for r in rows[:30]:
        print(round(r.self_device_time_total / 4, 2), r.count // 4, r.key[:136])
    return dict(peak=torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    with usage.Scope() as scope:
        stats = run()
    print(json.dumps(dict(**stats, scope=scope.report(), process=usage.process())))
