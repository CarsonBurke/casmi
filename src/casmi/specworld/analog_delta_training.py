"""Compiled update for acquisition-pooled analog evidence and current-model hard mining."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from casmi import batchbuf
from casmi.specworld.analog_delta import AnalogGeometry, exact_key_loss

CATALOGUE, WRITER, EDIT = 1, 2, 4


@dataclass(frozen=True)
class AnalogBatch:
    owners: int
    scans: int
    candidates: int
    neighbours: int
    donor_peaks: int
    births: int
    edit_channels: int
    condition_channels: int

    def layout(self):
        pairs = self.scans, self.candidates, self.neighbours
        peak = (*pairs, self.donor_peaks)
        slate = self.owners, self.candidates
        return batchbuf.layout({
            "donor_peaks": (np.float32, (*peak, 2)),
            "edit": (np.float16, (*peak, self.edit_channels)),
            "centres": (np.float32, (*peak, 3)),
            "allowed": (np.bool_, (*peak, 3)),
            "births": (np.float32, (*pairs, self.births, 2)),
            "condition": (np.float16, (*pairs, self.condition_channels)),
            "coverage": (np.float16, pairs),
            "response": (np.float16, (*pairs, 3 * self.donor_peaks + self.births)),
            "wrong_response": (np.float16, (*pairs, 3 * self.donor_peaks + self.births)),
            "owner": (np.int32, (self.scans,)),
            "positive": (np.bool_, slate),
            "eligible": (np.bool_, slate),
            "wrong_eligible": (np.bool_, slate),
            "source": (np.uint8, slate),
        })

    def views(self, buffer):
        return batchbuf.views(buffer, self.layout()[0])


def pool_scans(scores, owner, n_owners):
    """Average signed physical acquisitions with an explicit padding owner."""
    index = owner.long()
    values = scores.new_zeros(n_owners + 1, scores.size(1)).index_add(0, index, scores)
    counts = scores.new_zeros(n_owners + 1).index_add(0, index, torch.ones_like(scores[:, 0]))
    return values[:n_owners] / counts[:n_owners].clamp_min(1.).unsqueeze(-1)


def mine_hard(scores, eligible, positive, source, quotas):
    """Refresh hard negatives from the current reader while preserving exact-key uniqueness."""
    negative = eligible & ~positive
    chosen = positive
    admitted = []
    for flag, count in zip((CATALOGUE, WRITER, EDIT), quotas, strict=True):
        if not count:
            admitted.append(scores.new_zeros(()))
            continue
        pool = negative & (source.bitwise_and(flag) != 0)
        rank = scores.detach().masked_fill(~pool, -torch.inf)
        picked = rank.topk(count, dim=-1, sorted=False).indices
        selected = torch.zeros_like(pool).scatter_(-1, picked, True) & pool
        admitted.append(selected.sum().float())
        chosen = chosen | selected
    return chosen & eligible, torch.stack(admitted)


def score_slate(model, values, owners):
    geometry = AnalogGeometry(*(values[name] for name in AnalogGeometry._fields))
    transport = model.predict(geometry)
    return tuple(pool_scans(model.evidence(transport, values[name]), values["owner"], owners)
                 for name in ("response", "wrong_response"))


def analog_objective(model, values, owners, quotas):
    scores, wrong = score_slate(model, values, owners)
    eligible = values["eligible"]
    positive = values["positive"]
    chosen, admitted = mine_hard(scores, eligible, positive, values["source"], quotas)
    nll = exact_key_loss(scores, positive, chosen)
    # The permuted spectrum gets the same slate, acquisitions and independent
    # null references. Penalize nonuniform ranks even among unmined rows.
    wrong_eligible = values["wrong_eligible"]
    count = wrong_eligible.sum(-1).clamp_min(1)
    safe = wrong.float().masked_fill(~wrong_eligible, 0.)
    mean = safe.sum(-1) / count
    lse = safe.masked_fill(~wrong_eligible, torch.finfo(torch.float32).min).logsumexp(-1)
    paired = wrong_eligible.sum(-1) > 1
    guard = (lse - mean - count.float().log()).masked_fill(~paired, 0.)
    guard = guard.sum() / paired.sum().clamp_min(1)
    loss = nll + .25 * guard
    summary = torch.stack((nll.detach(), guard.detach(), (chosen & ~positive).sum().float()))
    return loss, torch.cat((summary, admitted))
