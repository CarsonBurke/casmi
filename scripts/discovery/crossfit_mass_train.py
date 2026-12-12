"""One shared physical FIT read, independent fresh optimizers and distinct catalogue objectives."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from casmi.inverse import crossfit_mass as objective
from casmi.inverse import refit
from scripts.discovery import (
    adaptive_fit,
    fit_structure_train,
    isomer_fit,
    rel_bank,
    rel_oof_train,
    rotation_inputs,
)
from scripts.discovery import crossfit_mass_bank as bank
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

BANK = "4844f878aef79e616aa4232ab80f1d664e03f8911e7a8eb476d794d2313c976a"
ROWS = "f0999f4308a16bf32b488a72999d9e6fe979d54ebf39719ba746d771469428a5"
LIVE = "e5551d805af0d36078f4b2d2c0d36f2543cb203b60892f0970b76240b0fce060"
SAMPLED = "bc1f91be0723d780b3f59f88f98dfdb7748cbf76471d48e0ed02f520681213b0"
BUCKET = "fbb9cd139f9b4c39204f7ad1abb4ccee7568404365d399d05ae119114e7884b0"


def shared_offsets(ids, groups, off, neg):
    """Locate the 0..32 live positions per query inside its compact formula batch."""
    selected = groups[ids]
    starts = off[selected].astype(np.int32)
    sizes = np.diff(off)[selected]
    local = np.zeros_like(starts, dtype=np.int32)
    for b, lo, dest in zip(
        neg.reshape(-1, neg.shape[-1]),
        starts.reshape(-1, ids.shape[-1]),
        local.reshape(-1, ids.shape[-1]),
        strict=True,
    ):
        dest[:] = np.searchsorted(b, lo)
    local[sizes == 0] = 0
    end = local + sizes - 1
    nonempty = sizes > 0
    require(
        np.all(end < neg.shape[-1])
        and np.array_equal(np.take_along_axis(neg, local, axis=2)[nonempty], starts[nonempty])
        and np.array_equal(np.take_along_axis(neg, end, axis=2)[nonempty], (starts + sizes - 1)[nonempty]),
        "foreign compact position",
    )
    return local


def rotating_head(prefix, turn):
    """One exact representative per rank interval per epoch with balanced full cycles."""
    start = np.array(bank.BOUNDARIES[:-1])
    width = np.diff(bank.BOUNDARIES)
    require(
        prefix.shape == (len(turn), bank.DEPTH)
        and turn.shape == (len(prefix), bank.HEAD)
        and np.all(turn < width),
        "bad stratum offset",
    )
    result = np.empty((bank.EPOCHS, len(turn), bank.HEAD), np.int32)
    for e, out in enumerate(result):
        j = start + (turn + e) % width
        out[:] = np.take_along_axis(prefix, j, axis=1)
    return result


class Training:
    def __init__(self, inputs, proposal):
        require(
            np.array_equal(inputs.spectra.owners, proposal.owners)
            and np.array_equal(inputs.groups, proposal.groups)
            and np.array_equal(np.diff(proposal.off), np.minimum(proposal.population, bank.K)),
            "wrong support cells",
        )
        full, _ = rel_bank.open_bank()
        start = perf_counter()
        self.bits, read = fit_structure_train._upload(full.bits, proposal.slots)
        copied = perf_counter() - start
        print("Public slots", len(proposal.slots), "read", read, "cache", copied, flush=True)
        self.owners = data.Device(inputs)
        self.prior = self.owners.prior()
        ids, live, neg, self.widths, self.stats = rel_oof_train.schedule(inputs.groups, proposal.off)
        offsets = shared_offsets(ids, inputs.groups, proposal.off, neg)
        self.stats.update(
            bank=BANK,
            slots=len(proposal.slots),
            read_s=read,
            cache_s=copied,
            local=data.sha(offsets),
            prior=data.sha(self.prior.cpu().numpy()),
            maps=data.sha(proposal.maps),
            prefix=data.sha(proposal.prefix),
            turn=data.sha(proposal.turn),
        )
        require(
            self.stats["rows"] == ROWS
            and self.stats["live"] == LIVE
            and self.stats["negatives"] == SAMPLED
            and self.stats["bucket_sha"] == BUCKET
            and self.stats["without_sharing"] == 54_002_784,
            "different control batches",
        )
        device = self.bits.device
        self.local = torch.as_tensor(offsets, device=device)
        self.lr = torch.as_tensor(
            base.learning_rates(base.EPOCHS * len(live)).reshape(ids.shape[:2]), device=device
        )
        self.rows = torch.as_tensor(ids, device=device)
        self.live = torch.as_tensor(live, device=device)
        self.neg = rotation_inputs.remap(
            torch.as_tensor(neg, device=device), torch.tensor(proposal.maps, device=device)
        ).long()
        self.population = torch.tensor(proposal.population[inputs.groups], device=device)
        self.prefix = torch.tensor(proposal.prefix, device=device)
        self.cycle = torch.as_tensor(rotating_head(proposal.prefix, proposal.turn), device=device)
        self.strata = torch.tensor(np.diff(bank.BOUNDARIES), device=device, dtype=torch.float32).log()
        self.rank = torch.arange(bank.K, device=device)


class Update(adaptive_fit.Update):
    def __init__(self, arm, table):
        require(arm in objective.ARMS, "unknown objective")
        super().__init__("structure", table, None)
        self.arm = arm
        self.local = torch.empty_like(table.local[0, 0])
        self.stratified = arm == "stratified"
        self.phase = torch.zeros((), device=table.bits.device, dtype=torch.long)
        self.epochs = torch.arange(bank.EPOCHS, device=table.bits.device)

    def select(self, epoch, batch):
        width = super().select(epoch, batch)
        self.local.copy_(self.table.local[epoch, batch])
        if self.stratified:
            self.phase.copy_(self.epochs[epoch])
        return width

    def gather(self, width):
        table = self.table
        n = table.population[self.ids]
        mask = table.rank < n[:, None]
        local = torch.where(mask, self.local[:, None] + table.rank, 0)
        addresses = self.addr[:width]
        adjustment = None
        if self.arm != "uniform":
            exact = bank.DEPTH if self.stratified else bank.HEAD
            prefix = table.prefix[self.ids, :exact]
            active = n > bank.K
            head = table.cycle[self.phase.expand_as(self.ids), self.ids] if self.stratified else prefix
            mask = objective.residual_mask(addresses[local], mask, prefix, active)
            n = n - active.long() * exact
            # Every active row has all strata. Smaller inventories are
            # already exact in the shared catalogue and pay no head term.
            log_weight = table.strata if self.stratified else 0.0
            adjustment = torch.where(active[:, None], log_weight, -torch.inf)
            addresses = torch.cat((addresses, head.reshape(-1)))
        return isomer_fit.project(table.bits, addresses), local, mask, n, adjustment

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        owners = self.table.owners
        ids = self.ids
        negative, local, mask, residual, adjustment = self.gather(width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = objective.objective(
                self.net,
                *owners.observations(ids),
                owners.fingerprints(ids),
                owners.groups[ids],
                self.live,
                negative,
                shared=width,
                local=local,
                mask=mask,
                residual=residual,
                private_adjustment=adjustment,
                uncertainty=self.arm == "uncertainty",
                kernel=base.KERNEL,
            )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


@torch.no_grad()
def check_gather(train):
    """Check active groups, private scores and the 64-bit projection beyond 4 GiB."""
    table = train.table
    border = 2**32 // table.bits.shape[1]
    probe = torch.tensor(
        [0, border, border + 1, len(table.bits) - 2, len(table.bits) - 1], device=table.bits.device
    )
    require(
        torch.equal(
            isomer_fit.project(table.bits, probe),
            refit.unpack(table.bits[probe], table.owners.shifts).bfloat16(),
        ),
        "wrapped private address",
    )
    for epoch, b in ((0, 0), (23, len(table.live) - 1)):
        width = train.select(epoch, b)
        packed, local, mask, residual, adjustment = train.gather(width)
        actual = table.population[train.ids]
        k = mask.sum(1)
        require(
            ((k <= residual) & ((k > 0) | (residual == 0))).all().item()
            and torch.equal(k[actual <= bank.K], actual[actual <= bank.K])
            and (local < width).all().item(),
            "unsupported residual",
        )
        if adjustment is not None:
            n = len(train.ids)
            indices = (
                table.cycle[epoch, train.ids] if train.stratified else table.prefix[train.ids, : bank.HEAD]
            )
            chosen = indices[::128].long().reshape(-1)
            physical = refit.unpack(table.bits[chosen], table.owners.shifts)
            require(
                torch.equal(packed[width:].view(n, bank.HEAD, -1)[::128].flatten(0, 1), physical.bfloat16()),
                "private projection mismatch",
            )


def optimize(arm, table, epochs, *, profile):
    train = Update(arm, table)
    if profile:
        check_gather(train)
    graphs, timers, history = {}, [], []
    steps = 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Graphs keep no outputs between invocations. Model, optimizer and per-owner
    # history were allocated before capture and all bucket replays are serial.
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
