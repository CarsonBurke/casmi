"""Deterministic measured-to-molecular direction adapter, compiled BF16 CUDA only."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AlignmentConfig:
    embedding_dim: int = 512
    formula_features: int = 13
    hidden_dim: int = 512
    arm: str = 'A'

    def __post_init__(self):
        if self.arm not in ('A', 'F') or min(self.embedding_dim, self.formula_features, self.hidden_dim) < 1:
            raise ValueError('positive dimensions and A/F arm required')


class MeasuredAlignment(nn.Module):
    def __init__(self, config: AlignmentConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(nn.Linear(config.formula_features + (config.embedding_dim if config.arm == 'A' else 0), config.hidden_dim),
                                     nn.SiLU(), nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU())
        self.output = nn.Linear(config.hidden_dim, config.embedding_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, measured, formula):
        if measured.device.type != 'cuda':
            raise ValueError('alignment model execution requires queued CUDA')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            correction_input = torch.cat([measured, formula], -1) if self.config.arm == 'A' else formula
            offset = self.output(self.encoder(correction_input))
        return F.normalize(measured.float() + offset.float(), dim=-1)


def alignment_loss(predicted, target, identity, temperature=.07, contrast_weight=1.):
    """Angular anchor and multi-positive metric-identity contrast; no false negatives.

    Candidate occurrences are reweighted inversely by identity multiplicity, so
    duplicates do not receive extra posterior mass solely because of sampling.
    """
    similarity = predicted.float() @ target.float().T / temperature
    positives = identity[:, None] == identity[None, :]
    counts = positives.sum(0).float()
    weighted = similarity - counts.log()[None]
    numerator = torch.logsumexp(weighted.masked_fill(~positives, -torch.inf), -1)
    contrast = torch.logsumexp(weighted, -1) - numerator
    angular = 1 - (predicted.float() * target.float()).sum(-1)
    return angular + contrast_weight * contrast, angular, contrast
