"""Quartile-conditioned emission model with exchangeable ties."""

import torch
from torch import nn

from casmi.inverse import poly_hydrogen

LEVELS = 4
ADDUCTS = 24


def assignments(intensity):
    """Each column sums to one. Each row of each sample sums to 1/4 of the scan size."""
    n = intensity.shape[1]
    if n % LEVELS:
        raise ValueError("expected complete quartiles")
    left = torch.searchsorted(intensity, intensity)[:, None]
    right = torch.searchsorted(intensity, intensity, right=True)[:, None]
    start = torch.arange(LEVELS, device=intensity.device)[None, :, None] * (n // LEVELS)
    count = (torch.minimum(right, start + n // LEVELS) - torch.maximum(left, start)).clamp_min(0)
    return count.float() / (right - left)


class Condition(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.ordinary = original
        self.level = nn.Embedding(LEVELS, original.embedding_dim)

    def forward(self, address):
        return self.ordinary(address % ADDUCTS) + self.level(address // ADDUCTS)


class Emitter(poly_hydrogen.Emitter):
    def __init__(self, carriers):
        super().__init__(carriers)
        self.adduct = Condition(self.adduct)

    def response(self, graph, obs, tree, level):
        # Only the learned environmental embedding changes. Carrier phases use
        # the original acquisition ID, independent of the intensity label.
        conditioned = obs._replace(adduct=obs.adduct + ADDUCTS * level)
        params = self.parameters_for(graph, conditioned, tree)
        return self.spectrum(graph, obs, tree, params)
