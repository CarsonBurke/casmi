"""Contrast rival chemical identities *after* restoring all precursor routes.

The nominal log score distinguishes isomers. Its absolute level determines
whether a composition can displace another. Those two decisions have quite
different robustness to an error in total predicted fragmentation activity.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import path_marginal, yield_reader

ARMS = ("restricted", "blind", "cross", "outside", "separated")


class Coverage(nn.Module):
    """Posterior chance the answer is in the menu, trained on actual misses.

    Any shift of all retrieval log scores, including the exhaustive
    partition, cancels. A common shift of measured molecule evidence does
    not cancel. Gradients on missed queries reduce that evidence.
    """

    def __init__(self):
        super().__init__()
        self.prior = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        self.log_sensitivity = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.prior[-1].weight)
        nn.init.constant_(self.prior[-1].bias, 1.5)

    @staticmethod
    def describe(prior: Tensor, exhaustive: Tensor) -> tuple[Tensor, Tensor]:
        valid = torch.isfinite(prior)
        z = prior.logsumexp(1)
        logp = prior - z[:, None]
        probability = logp.exp()
        entropy = -(probability * torch.where(valid, logp, 0)).sum(1)
        x = torch.stack(
            (
                (z - exhaustive).clamp(-12.0, 0),
                probability.amax(1),
                entropy / 4.0,
                valid.sum(1).float().log1p() / 5.0,
            ),
            1,
        )
        return z, x

    def forward(self, baseline: Tensor, features: Tensor, posterior: Tensor) -> Tensor:
        change = posterior.logsumexp(1) - baseline
        return self.prior(features).squeeze(1).float() + self.log_sensitivity.sigmoid() * change


class Reader(yield_reader.Reader):
    """Keep the same chemistry across the five training objectives."""

    def __init__(self, arm: str):
        if arm not in ARMS:
            raise ValueError("unknown composition objective")
        super().__init__("repeat")
        self.coverage = Coverage() if arm == "outside" else None

    def response(self, primary, peaks, environment, second, neighbors):
        mass, area = self.rates(primary, peaks, environment, second)
        weight = self.reliability(peaks, neighbors)
        return path_marginal.activity(mass, area, weight, primary[3])


def objective(
    arm: str,
    increments: Tensor,
    prior: Tensor,
    groups: Tensor,
    targets: Tensor,
    active: Tensor,
    *,
    coverage=None,
    description=None,
) -> Tensor:
    """Return summed training loss, conditional log loss, hits and reached.

    Every row has a finite prior for at least one position. Group -1 is
    padding, and target K is an observed search failure. The restricted
    contrast sees only the composition of the retained true answer. Never
    use this training-only mask to compute an emitted score.
    """
    if arm not in ARMS or prior.shape != groups.shape or targets.shape != prior.shape[:1]:
        raise ValueError("wrong grouped competition")
    hierarchical = arm == "separated"
    if increments.shape != ((2, *prior.shape) if hierarchical else prior.shape):
        raise ValueError("missing or extra latent channels")
    reached = targets < prior.size(1)
    chosen = targets.masked_fill(~reached, 0)
    if hierarchical:
        valid = groups >= 0
        score = path_marginal.tensor_prices(groups, prior.masked_fill(~valid, 0), increments)
        score = score.masked_fill(~valid, -torch.inf)
    else:
        score = prior + increments
    if arm == "restricted":
        same = groups == groups.gather(1, chosen[:, None])
        score = score.masked_fill(~same & reached[:, None], -torch.inf)
    keep = reached & active
    nll = F.cross_entropy(score, chosen, reduction="none")
    order = torch.where(keep, nll, 0).sum()
    hits = ((chosen == score.argmax(1)) & keep).sum()
    loss = order
    if arm == "outside":
        if coverage is None or description is None:
            raise ValueError("missing coverage quantities")
        hit_logit = coverage(*description, score)
        accept = F.binary_cross_entropy_with_logits(hit_logit, reached.float(), reduction="none")
        loss = order + torch.where(active, accept, 0).sum()
    return torch.stack((loss, order, hits, keep.sum()))
