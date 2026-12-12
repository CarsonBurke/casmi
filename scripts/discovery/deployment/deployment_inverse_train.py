"""Matched independent inverse fits. No addresses, scope or chemical classes enter the network."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi.inverse import pair_objective, refit
from scripts.discovery import (
    adaptive_fit,
    crossfit_mass_train,
    deployment_inverse_labels,
    deployment_menu_projection,
    fit_projection,
    isomer_fit,
    rel_oof_train,
    rotation_inputs,
)
from scripts.discovery import deployment_inverse_bank as bank
from scripts.discovery import deployment_inverse_stream as stream
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("mixed", "balanced")


def objective(
    model,
    indices,
    measurement,
    bits,
    composition,
    live,
    negative,
    local,
    valid,
    log_weight,
    weight,
    *,
    kernel,
):
    """38350 with an exact compact negative reduction and an owner-wise multiplier."""
    query, logits = model.spectrum(indices, measurement, kernel=kernel)
    bce = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1)
    scores = (query @ model.candidate(bits).T).float()
    other = model.negative_scores(query, negative).gather(1, local).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    member = (composition[:, None] == composition[None, :]) & live[None, :]
    member.fill_diagonal_(True)
    measured = scores.masked_fill(~member, -torch.inf)
    random = (other + log_weight[:, None]).masked_fill(~valid, -torch.inf)
    expanded = torch.cat((measured, random), dim=1).logsumexp(1) - scores.diagonal()
    paired = pair_objective.paired_loss(scores, composition, live)
    w = weight * live
    bce = (w * bce).sum()
    retrieval = (w * retrieval).sum()
    conditional = (w * conditional.masked_fill(~live, 0)).sum()
    expanded = (w * expanded).sum()
    loss = 64 * bce + retrieval + expanded + (w * paired).sum()
    return torch.stack((loss, bce, retrieval, conditional, expanded))


class Positive(data.Device):
    """Load each signed role, upload to its final addresses and release the host bytes."""

    def __init__(self, proposal, widths):
        shape = (len(proposal.owners), max(widths))
        self.indices = torch.full(shape, refit.WIDTH, dtype=torch.int32, device="cuda")
        self.weights = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
        self.packed = torch.empty((shape[0], refit.BITS // 8), dtype=torch.uint8, device="cuda")
        self.groups = torch.tensor(proposal.groups, device="cuda")
        self.shifts = torch.arange(7, -1, -1, device="cuda").byte()
        start = 0
        for i, width in enumerate(widths):
            if not i:
                fit = fit_projection.load()
                x, bits = fit.spectra, fit.bits
                del fit
            else:
                x = deployment_menu_projection.load(bank.INPUTS)
                bits = deployment_inverse_labels.load(bank.LABELS, x.owners)
            dest = slice(start, start + len(x.owners))
            require(
                np.array_equal(x.owners, proposal.owners[dest])
                and np.diff(x.indptr).max() == width
                and x.width == refit.WIDTH,
                "owner or measurement drift",
            )
            shard = data.Device(data.Inputs(x, bits, proposal.groups[dest], {}))
            self.indices[dest, :width].copy_(shard.indices)
            self.weights[dest, :width].copy_(shard.weights)
            self.packed[dest].copy_(shard.packed)
            start = dest.stop
            del x, bits, shard
        require(start == shape[0], "incomplete training roles")


class Table:
    def __init__(self):
        start = perf_counter()
        support = bank.receipt(stream.BANK)
        proposal = bank.load(stream.BANK)
        self.bits, upload = stream.upload(proposal.logical)
        print("Packed", upload, flush=True)
        self.owners = Positive(proposal, support["stats"]["widths"])
        self.prior = self.owners.prior()
        ids, live, neg, self.widths, stats = rel_oof_train.schedule(proposal.groups, proposal.off)
        local = crossfit_mass_train.shared_offsets(ids, proposal.groups, proposal.off, neg)
        n = np.diff(proposal.off)[proposal.groups]
        require(
            stats["without_sharing"] == support["stats"]["draws"]
            and ids.shape == (base.EPOCHS, (bank.N + data.BATCH - 1) // data.BATCH, data.BATCH)
            and n.max() == isomer_fit.CHUNK
            and n.min() == 0,
            "invalid production schedule",
        )
        device = self.bits.device
        self.lr = torch.as_tensor(
            base.learning_rates(base.EPOCHS * len(live)).reshape(ids.shape[:2]), device=device
        )
        self.rows = torch.as_tensor(ids, device=device)
        self.live = torch.as_tensor(live, device=device)
        self.neg = rotation_inputs.remap(
            torch.as_tensor(neg, device=device), torch.tensor(proposal.maps, device=device)
        )
        self.local = torch.as_tensor(local, device=device)
        self.scale = torch.tensor(proposal.log_weight[proposal.groups], device=device)
        self.size = torch.as_tensor(n, device=device)
        self.rank = torch.arange(isomer_fit.CHUNK, device=device)
        self.weight = torch.tensor(proposal.weight, device=device)
        self._audit(proposal)
        self.stats = dict(
            **stats,
            **upload,
            bank=stream.BANK,
            local=data.sha(local),
            scale=data.sha(self.scale.cpu().numpy()),
            prior=data.sha(self.prior.cpu().numpy()),
            weight=data.sha(proposal.weight),
            total_s=perf_counter() - start,
        )
        print("Ready", self.stats, flush=True)

    @torch.no_grad()
    def _audit(self, proposal):
        """Check each pass at the full and final batches including high byte offsets and sentinels."""
        n = len(proposal.logical)
        border = 2**32 // stream.WIDTH
        sel = torch.tensor([0, border, border + 1, n - 1, n], device=self.bits.device)
        require(
            torch.equal(
                isomer_fit.project(self.bits, sel),
                refit.unpack(self.bits[sel], self.owners.shifts).bfloat16(),
            ),
            "wrapped projection",
        )
        family = torch.tensor(np.r_[proposal.family, np.int32(-1)], device=self.bits.device)
        lower, upper = torch.aminmax(self.neg)
        require(lower.item() >= 0 and upper.item() <= n, "misaddressed schedule")
        for b in (0, -1):
            ids = self.rows[:, b]
            pos = self.local[:, b, :, None] + self.rank
            mask = self.rank < self.size[ids, None]
            start = self.neg[:, b].gather(1, pos.masked_fill(~mask, 0).flatten(1).long()).view_as(pos)
            require(
                ((family[start] == self.owners.groups[ids, None]) | ~mask).all().item()
                and ((pos < torch.tensor(self.widths[:, b], device=self.bits.device)[:, None, None]) | ~mask)
                .all()
                .item(),
                "foreign compact negative",
            )


class Update(adaptive_fit.Update):
    def __init__(self, arm, table):
        require(arm in ARMS, "invalid treatment")
        super().__init__("structure", table, None)
        self.weight = table.weight if arm == "balanced" else torch.ones_like(table.weight)
        self.local = torch.empty_like(table.local[0, 0])

    def select(self, epoch, batch):
        self.local.copy_(self.table.local[epoch, batch])
        return super().select(epoch, batch)

    def __call__(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        t = self.table
        ids = self.ids
        mask = t.rank < t.size[ids, None]
        local = (self.local[:, None] + t.rank).masked_fill(~mask, 0)
        alternative = isomer_fit.project(t.bits, self.addr[:width].long())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = objective(
                self.net,
                *t.owners.observations(ids),
                t.owners.fingerprints(ids),
                t.owners.groups[ids],
                self.live,
                alternative,
                local,
                mask,
                t.scale[ids],
                self.weight[ids],
                kernel=base.KERNEL,
            )
        (losses[0] / self.denom).backward()
        self.optimizer.step()
        self.totals.add_(losses.detach())


def optimize(arm, table, epochs):
    """Use the 38350 eager warmup and shared graph pool with the weighted update."""
    train = Update(arm, table)
    steps = 0
    graphs, timers, history = {}, [], []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    pool = torch.cuda.graph_pool_handle()
    with torch.cuda.stream(stream):
        for e in range(epochs):
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record()
            train.totals.zero_()
            for b in range(len(table.live)):
                width = train.select(e, b)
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
            after.record()
            timers.append((before, after))
    torch.cuda.current_stream().wait_stream(stream)
    values = (torch.stack(history) / bank.N).cpu().numpy()
    require(
        np.isfinite(values).all()
        and int(train.optimizer.state[train.net.mass]["step"]) == steps == epochs * len(table.live),
        "nonfinite loss or shifted schedule",
    )
    times = [a.elapsed_time(b) / 1000 for a, b in timers]
    print(arm, steps, sum(times), values[-1].tolist(), flush=True)
    return train.net, dict(
        steps=steps,
        seconds=times,
        loss=values.tolist(),
        widths=sorted(graphs),
        parameters=sum(p.numel() for p in train.net.parameters()),
    )
