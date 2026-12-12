"""Fixed 39727 support and 39805 draw order. Only routing of gradients changes."""

from __future__ import annotations

import numpy as np
import torch

from casmi.inverse import rival_gradient
from scripts.discovery import crossfit_mass_bank, crossfit_mass_train
from scripts.discovery import refit_model as base
from scripts.discovery.refit_model_data import require


def census(group, population, rows, live, offset):
    """Verify that compact positions identify the same shared columns throughout every peer set."""
    require(
        rows.ndim == 3
        and rows.shape == offset.shape
        and live.shape == rows.shape[1:]
        and live.dtype == bool
        and (rows >= 0).all()
        and (rows < len(group)).all()
        and (group >= 0).all()
        and (group < len(population)).all(),
        "invalid peer assignment",
    )
    n = int(live.sum())
    slot = np.arange(rows.shape[1])[:, None] * len(population)
    count = np.zeros(rows.shape[-1] + 1, dtype=np.int64)
    active = np.zeros_like(count)
    for owners, local in zip(rows, offset, strict=True):
        keys = (slot + group[owners])[live]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_keys)) + 1, n]
        positions = local[live][order]
        require(np.all((np.diff(sorted_keys) != 0) | (np.diff(positions) == 0)), "peer address mismatch")
        size = np.diff(boundaries)
        eligible = population[sorted_keys[boundaries[:-1]] % len(population)] > crossfit_mass_bank.K
        count += np.bincount(size, minlength=len(count)) * np.arange(len(count))
        active += np.bincount(size[eligible], minlength=len(count)) * np.arange(len(count))
    require(count.sum() == len(rows) * n, "lost measurements")
    return dict(
        singleton=int(count[1]),
        complete=int(count.sum() - active.sum()),
        informative=int(active[2:].sum()),
        histogram={str(i): [int(count[i]), int(active[i])] for i in np.flatnonzero(count)},
    )


class Update(crossfit_mass_train.Update):
    def __init__(self, arm, table):
        require(arm in rival_gradient.ARMS, "unsupported projection")
        super().__init__("leaders", table)
        self.policy = arm

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        table = self.table
        owners = table.owners
        ids = self.ids
        negative, local, keep, remaining, adjustment = self.gather(width)
        population = table.population[ids]
        mask = table.rank < population[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = rival_gradient.objective(
                self.net,
                *owners.observations(ids),
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                negative,
                shared=width,
                local=local,
                mask=mask,
                population=population,
                remainder_mask=keep,
                residual=remaining,
                adjustment=adjustment,
                arm=self.policy,
                kernel=base.KERNEL,
            )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


def optimize(arm, table, epochs, *, profile):
    """Use the original 39805 eager warmup, shared-pool widths and complete updates."""
    train = Update(arm, table)
    if profile:
        crossfit_mass_train.check_gather(train)
    graphs, timers, history = {}, [], []
    steps = 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.stream(stream):
        for epoch in range(epochs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            train.totals.zero_()
            for b in range(len(table.live)):
                width = train.select(epoch, b)
                if steps < 4:
                    train(width)
                else:
                    if width not in graphs:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=pool, stream=stream):
                            train(width)
                        graphs[width] = graph
                    graphs[width].replay()
                steps += 1
            history.append(train.totals.clone())
            end.record()
            timers.append((start, end))
    torch.cuda.current_stream().wait_stream(stream)
    losses = (torch.stack(history) / len(table.owners.packed)).cpu().numpy()
    require(
        np.isfinite(losses).all()
        and int(train.optimizer.state[train.net.mass]["step"]) == steps == epochs * len(table.live),
        "invalid training trajectory",
    )
    times = [a.elapsed_time(b) * 1e-3 for a, b in timers]
    print(arm, steps, sum(times), losses[-1].tolist(), flush=True)
    return train.net, dict(
        steps=steps,
        seconds=times,
        loss=losses.tolist(),
        widths=sorted(graphs),
        parameters=sum(p.numel() for p in train.net.parameters()),
    )
