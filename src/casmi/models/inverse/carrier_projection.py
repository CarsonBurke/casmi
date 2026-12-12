"""Integrate antisymmetric contact-margin changes under the frozen conditional offer mass."""

import torch


def corrections(signal, counts, prices, groups):
    """One row per owner, evidence [models, owner, candidate, peak], paired multiplicities."""
    n, m = counts.long().unbind(-1)
    code = (n << 32) | m
    same = (code[:, :, None] == code[:, None, :]) & (code[:, :, None] > 0)
    size = same.sum(-1)
    formula = groups[:, :, None] == groups[:, None, :]
    weight = prices[:, None, :].masked_fill(~formula, -torch.inf).softmax(-1)
    weight = weight.masked_fill((size < 2) | (groups[:, :, None] < 0), 0) / size.clamp_min(1).float().sqrt()
    result = []
    for x in signal:
        payoff = (same * x[:, :, None]).sum(-1)
        margin = payoff - payoff.transpose(1, 2)
        result.append((margin * weight).sum(-1))
    return torch.stack(result)
