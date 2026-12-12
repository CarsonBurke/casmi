"""Estimate whether all scored identities are wrong from physical evidence alone."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class OutsideHead(nn.Module):
    """Compare the physical posterior's expected representation to a typical rival.

    No absolute logit level, context priors, candidate positions or target enter
    the head. The dual-stream ranker's order conditional on a hit is preserved.
    """

    def __init__(self, width: int, *, detach: bool = False) -> None:
        super().__init__()
        self.detach = detach
        self.state_norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(nn.Linear(width * 2 + 7, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(
        self, hidden: torch.Tensor, scores: torch.Tensor, valid: torch.Tensor, unexplained: torch.Tensor
    ) -> torch.Tensor:
        if self.detach:
            hidden, scores, unexplained = hidden.detach(), scores.detach(), unexplained.detach()
        cv = valid.bool()
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            n = cv.sum(-1, keepdim=True).float()
            logits = scores.float().masked_fill(~cv, -torch.inf)
            logits = torch.where(n > 0, logits, torch.zeros_like(logits))
            log_prob = logits.log_softmax(-1).masked_fill(~cv, 0.0)
            mass = log_prob.exp().masked_fill(~cv, 0.0)
            state = self.state_norm(hidden.float().masked_fill(~cv[..., None], 0.0))
            posterior = torch.bmm(mass[:, None], state).squeeze(1)
            mean = torch.bmm((cv.float() / n.clamp_min(1))[:, None], state).squeeze(1)
            entropy = -(mass * log_prob).sum(-1, keepdim=True)
            stats = torch.cat(
                [
                    posterior,
                    posterior - mean,
                    unexplained.float(),
                    n.log1p(),
                    entropy,
                    mass.amax(-1, keepdim=True),
                ],
                dim=-1,
            )
            logit = self.readout(stats).squeeze(-1)
            # Empty supports are normally settled before model evaluation.
            return torch.where(n.squeeze(-1) > 0, logit, torch.full_like(logit, torch.inf))


def outside_loss(logit: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Every nonempty slate is a trial, including genuinely unreached answers."""
    missing = target.eq(-1)
    active = valid.any(-1)
    raw = F.binary_cross_entropy_with_logits(
        logit.float().masked_fill(~active, 0.0), missing.float(), reduction="none"
    )
    return (raw * active).sum() / active.sum().clamp_min(1)


def outside_metrics(logits: np.ndarray, target: np.ndarray) -> dict:
    """Evaluate all questions. The empirical prevalence is a hindsight baseline."""
    y = target == -1
    z = logits.astype(np.float64)
    if not np.isfinite(z).all() or len(z) == 0:
        raise ValueError("missing outside predictions")
    p = np.exp(-np.logaddexp(0.0, -z))
    return {
        "n": len(z),
        "n_misses": int(y.sum()),
        "mean_prediction": float(p.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "prevalence_brier": float(y.var()),
        "nll": float(np.logaddexp(0.0, np.where(y, -z, z)).mean()),
    }
