"""Learn how formula, proposal and within-formula comparisons change source odds."""

import torch
from torch import nn
from torch.nn import functional as F

from casmi.rival import RivalPosterior, objective


def group_partition(scores, group, valid):
    """Log sum of scores' exponentials in each key's own formula and source.

    Group numbers are gather indices only. Floating point reductions take
    place in fp32, even under automatic mixed precision.
    """
    s = scores.float().masked_fill(~valid, -torch.inf)
    empty = torch.full_like(s, -torch.inf)
    center = empty.scatter_reduce(1, group, s.detach(), "amax").gather(1, group)
    # Invalid slots can point to an otherwise empty group.
    center = center.masked_fill(~valid, 0)
    weight = (s - center).exp()
    total = torch.zeros_like(s).scatter_add(1, group, weight).gather(1, group)
    return center + total.masked_fill(~valid, 1).log()


def within_group(scores, delta, group, valid):
    """Redistribute conditional probability without changing any group's mass."""
    proposed = scores + delta
    shift = group_partition(scores, group, valid) - group_partition(proposed, group, valid)
    return (proposed + shift).masked_fill(~valid, -torch.inf)


def _route_partition(scores, masks):
    # Keep the empty-route adjoint finite when a question has one source only.
    x = scores[:, None].masked_fill(~masks, torch.finfo(scores.dtype).min)
    return x.logsumexp(-1).masked_fill(~masks.any(-1), 0)


def update_source(scores, evidence, delta, generated, valid):
    """Give each source its expected likelihood ratio under *spectral* weights.

    The within-source correction uses the full context. Replacing its
    partition shift prevents a popular rival from changing source odds.
    """
    masks = torch.stack((valid & ~generated, valid & generated), dim=1)
    proposal = scores + delta
    conditional = _route_partition(proposal, masks) - _route_partition(scores, masks)
    marginal = _route_partition(evidence + delta, masks) - _route_partition(evidence, masks)
    shift = marginal - conditional
    return (proposal + torch.where(generated, shift[:, 1:], shift[:, :1])).masked_fill(~valid, -torch.inf)


def _residual(inputs, width):
    net = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, 1, bias=False))
    nn.init.zeros_(net[-1].weight)
    return net


class RivalPosteriorV3(RivalPosterior):
    """Distinguish a good formula from evidence unique to one of its isomers.

    Formula observations pool *both* sources. The partition for a local
    correction uses their intersection, so an isomer preference changes
    neither a formula's marginal mass nor the probability of discovery.
    """

    def __init__(self, width: int = 64):
        super().__init__(width)
        self.family = _residual(8, width)
        self.isomer = _residual(16, width)
        self.proposal = _residual(16, width)

    def forward(self, x, generated, valid, group, extra, formula, support):
        # The original normalized source model is an exact nested control.
        scores, evidence, outside = super().forward(x, generated, valid, True, False, True)
        shared = extra[..., :8]
        e = evidence.detach().masked_fill(~valid, 0)
        # The family and proposal corrections cannot access catalogue priors.
        # Support features include only the selected, pre-decoder pathways.
        family = self.family(shared).squeeze(-1).float()
        paths = extra[..., 8:13].sum(-1, keepdim=True).log1p()
        generator_input = torch.cat((extra[..., 8:], x[..., :5], e[..., None], paths), -1)
        proposal = self.proposal(generator_input).squeeze(-1).float().masked_fill(~generated, 0)
        delta = family * formula + proposal * support
        revised = update_source(scores, e, delta, generated, valid)

        # Gaps to the strongest spectral, correction and retrieval explanations
        # in the same formula, plus the gap to the collective explanation.
        local = torch.cat(
            (
                x[..., :3] - shared[..., :3],
                x[..., :3] - shared[..., 3:6],
                e[..., None],
                generated[..., None].float(),
                x[..., 8:],
            ),
            dim=-1,
        )
        adjustment = self.isomer(local).squeeze(-1).float()
        reranked = within_group(revised, adjustment, group, valid)
        if isinstance(formula, bool):
            formula = x.new_tensor(formula, dtype=torch.bool)
        # Bypass the cancelling partition gradients in the control. Adding
        # them separately can perturb the first Adam update by roundoff.
        corrected = torch.where(formula, reranked, revised)
        return torch.where(formula | support, corrected, scores), evidence, outside


def member_weights(x, generated, target):
    """Equal aggregate training weight in each observed NP x literature cell.

    Training targets only. These scalars enter the conditional loss and are
    never part of the model input or present at inference.
    """
    row = torch.arange(len(target), device=x.device)
    index = torch.where((target >= 0) & (target < x.size(1)), target, 0)
    db = (index == target) & ~generated[row, index]
    data = x[row, index]
    np_db = (data[:, 8] > 0) | (data[:, 9] > 0)
    cell = 2 * np_db.long() + (data[:, 11] > 0).long()
    count = ((cell[:, None] == torch.arange(4, device=x.device)) & db[:, None]).sum(0)
    denom = (count > 0).sum() * count[cell]
    return torch.where(db, db.sum() / denom.masked_fill(~db, 1), 1.0)


def grouped_objective(scores, evidence, outside, target, include, generated, weights, keep, balance):
    """Balance the DB conditional term only, preserving all other objectives."""
    base = objective(scores, evidence, outside, target, include)
    present = (target >= 0) & (target < scores.size(1))
    members = scores.masked_fill(generated, -torch.inf)
    pos = target.masked_fill(~present, 0)
    hit = present & ~generated.gather(1, pos[:, None]).squeeze(1)
    # Rows without a member target may have no DB candidates at all.
    conditional = F.cross_entropy(members.masked_fill(~hit[:, None], 0), pos, reduction="none")
    corrected = conditional * hit * (weights - 1) * keep.flatten()
    return base + balance * corrected.sum() / (target != -100).sum().clamp_min(1)
