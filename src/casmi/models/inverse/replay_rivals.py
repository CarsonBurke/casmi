"""A current-model tournament against one owner's own previously seen alternatives."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from casmi.inverse import acquisition, isomer, pair_objective, refit

DRAWS = 32
PASSES = 24


class Contest(NamedTuple):
    owner: Tensor
    step: Tensor
    positions: Tensor
    addresses: Tensor
    fresh: Tensor
    multiplicity: Tensor


class Replay:
    """Private, model-local addresses. Only current-step logits enter the loss."""

    def __init__(self, table):
        self.table = table
        self.count = len(table.owners.packed)
        self.sentinel = len(table.bits) - 1
        if self.sentinel >= 2**31:
            raise ValueError("catalogue address out of range")
        device = table.bits.device
        batch = table.rows.shape[-1]
        # Keep padded rows out of owner state, even when every pad repeats a live ID.
        self.scratch = torch.arange(self.count, self.count + batch, device=device)
        total = self.count + batch
        self.history = torch.full((total, DRAWS * PASSES), self.sentinel, dtype=torch.int32, device=device)
        self.winner = torch.full((total,), self.sentinel, dtype=torch.int32, device=device)
        self.steps = torch.zeros(total, dtype=torch.long, device=device)
        self.columns = torch.arange(DRAWS, device=device)
        # A separate draw for each owner and visit. This never advances the model's dropout stream.
        gen = torch.Generator(device=device).manual_seed(38232)
        self.draw = torch.rand((total, PASSES), device=device, generator=gen)

    @torch.no_grad()
    def prepare(self, ids, addresses, composition, live, negative_group, log_weight):
        owner = torch.where(live, ids, self.scratch)
        step = self.steps[owner]
        torch._assert_async((step < PASSES).all(), "owner exceeded replay schedule")
        old = self.history[owner]
        best = self.winner[owner, None]

        groups, order = torch.sort(negative_group)
        first = torch.searchsorted(groups, composition)
        count = torch.searchsorted(groups, composition, right=True) - first
        count = torch.where(live & (composition >= 0), count, 0)
        torch._assert_async((count <= DRAWS).all(), "too many proposals for a composition")
        valid = self.columns[None] < count[:, None]
        source = (first[:, None] + self.columns).masked_fill(~valid, 0)
        if len(addresses):
            pos = order[source]
            packet = addresses[pos].int().masked_fill(~valid, self.sentinel)
            expansion = log_weight[pos[:, 0]].float().masked_fill(count == 0, 0).exp()
        else:
            pos = source
            packet = torch.full_like(pos, self.sentinel, dtype=torch.int32)
            expansion = torch.ones_like(count, dtype=torch.float32)
        population = (count * expansion).round().long()
        packet, sort = packet.sort(dim=1)
        pos = pos.gather(1, sort)

        # Rotation can wrap inside a packet. Keep each repeated address exact,
        # and mark only previously unseen addresses for the next history write.
        col = torch.searchsorted(packet, old).clamp_max_(DRAWS - 1)
        seen = old != self.sentinel
        overlap = seen & (packet.gather(1, col) == old)
        repeats = torch.zeros_like(packet).scatter_add_(1, col, overlap.int())
        fresh = valid & (repeats == 0)
        left = population - seen.sum(1)
        n_fresh = fresh.sum(1)
        unique = (~valid[:, 1:] | (packet[:, 1:] != packet[:, :-1])).all()
        torch._assert_async(unique & (n_fresh == torch.minimum(left, count)).all(), "inconsistent rotation")

        # Exclude both routes of exact exposure from the old residual.
        keep = (best != self.sentinel) & (packet != best).all(1, keepdim=True)
        residual = seen & ~overlap & (old != best)
        ranks = residual.cumsum(1, dtype=torch.int32)
        remaining = ranks[:, -1:]
        u = self.draw[owner, step][:, None]
        rank = (u * remaining).int() + 1
        index = torch.searchsorted(ranks, rank).clamp_max_(old.shape[1] - 1)
        sampled = old.gather(1, index).masked_fill(remaining == 0, self.sentinel)
        linked = torch.cat((packet, best.masked_fill(~keep, self.sentinel), sampled), 1)

        mass = torch.where(fresh, (left / n_fresh.masked_fill(n_fresh == 0, 1))[:, None], valid.float())
        weight = torch.cat((mass, keep.float(), remaining.float()), 1)
        return Contest(owner, step, pos, linked, fresh, weight)

    @torch.no_grad()
    def advance(self, contest, live, raw):
        """Retain addresses only. Drop duplicate old packets from the history."""
        winner = raw.masked_fill(contest.multiplicity == 0, -torch.inf).argmax(1, keepdim=True)
        self.winner[contest.owner] = contest.addresses.gather(1, winner).squeeze(1)
        columns = contest.step[:, None] * DRAWS + self.columns
        new = contest.addresses[:, :DRAWS].masked_fill(~contest.fresh, self.sentinel)
        self.history[contest.owner[:, None], columns] = new
        self.steps[contest.owner] = contest.step + live.long()

    def expanded(self, model, query, scores, other, composition, live, contest):
        # Only the requesting owner sees the stored candidate. No cross-owner
        # multiplication or broadcast of 2B independently retrieved structures.
        addresses = contest.addresses[:, DRAWS:].contiguous().view(-1).long()
        data, _, _ = self.table.gather(addresses)
        embeddings = model.candidate(data).view(len(query), 2, -1)
        linked = torch.bmm(embeddings, query.unsqueeze(2)).squeeze(2).float()
        current = (
            other.gather(1, contest.positions)
            if other.shape[1]
            else scores.new_zeros(contest.positions.shape)
        )
        raw = torch.cat((current, linked), 1)
        self.advance(contest, live, raw)
        exact = (composition[:, None] == composition[None, :]) & live[None, :]
        exact.fill_diagonal_(True)
        within = scores.masked_fill(~exact, -torch.inf)
        sampled = raw + contest.multiplicity.log()
        log_z = torch.cat((within, sampled), 1).logsumexp(1)
        return (log_z - scores.diagonal()) * live


def objective(
    model: isomer.Isomer,
    indices: Tensor,
    weights: Tensor,
    bits: Tensor,
    composition: Tensor,
    live: Tensor,
    negative: Tensor,
    negative_group: Tensor,
    log_weight: Tensor,
    *,
    replay: Replay,
    ids: Tensor,
    addresses: Tensor,
    kernel: str = "dense",
    views: tuple[acquisition.View, acquisition.View] | None = None,
    extra: Callable[..., Tensor] | None = None,
) -> Tensor:
    """One step of the original paired objective with exact historical competitors."""
    contest = replay.prepare(ids, addresses, composition, live, negative_group, log_weight)
    query, logits = model.spectrum(indices, weights, kernel=kernel)
    per_owner = F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="none").mean(1)
    bce = (per_owner * live).sum()
    candidates = model.candidate(bits)
    scores = (query @ candidates.T).float()
    other = model.negative_scores(query, negative).float()
    retrieval, conditional = refit.ranking_loss(scores, composition, live)
    conditional = conditional.masked_fill(~live, 0.0)
    catalogue = replay.expanded(model, query, scores, other, composition, live, contest)
    paired = pair_objective.paired_loss(scores, composition, live)
    loss = 64 * bce + retrieval.sum() + catalogue.sum() + paired.sum()
    if views is not None:
        (ia, wa), (ib, wb) = views
        partial, _ = model.spectrum(torch.cat((ia, ib)), torch.cat((wa, wb)), kernel=kernel)
        a, b = (partial @ candidates.T).float().chunk(2)
        correction, regret = acquisition.coverage(scores, a, b, live)
        loss = loss + 0.25 * correction.sum() + 0.5 * regret.sum()
    if extra is not None:
        loss = loss + extra(logits, bits, composition, live, model.prior)
    return torch.stack((loss, bce, retrieval.sum(), conditional.sum(), catalogue.sum()))
