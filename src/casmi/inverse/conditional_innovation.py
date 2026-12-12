"""Estimate the part of an inverse energy explained by the measured path likelihood."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from casmi.inverse import cooperative_cleavage

ARMS = ("angular", "half", "scalar", "conditional")


def familiar(prior: Tensor, native: Tensor, effect: Tensor, same: Tensor, sigma: Tensor) -> Tensor:
    """Local marginal of exp(native), under the prior before native was added."""
    distance = (effect[:, :, None] - effect[:, None, :]) / sigma
    joint = (prior[:, None, :] - 0.5 * distance.square()).masked_fill(~same, -torch.inf)
    return joint.logsumexp(-1) - (joint - native[:, None, :]).logsumexp(-1)


def adjust(
    prior: Tensor,
    native: Tensor,
    physical: Tensor,
    groups: Tensor,
    alpha: Tensor,
    beta: Tensor,
    sigma: Tensor | None,
) -> Tensor:
    """Keep native contrasts local to the formula and the physical resolution.

    All tensors are on the restored (owner, offer) axis. Padding is a separate
    group of finite placeholders until after all differences of log partitions.
    """
    valid = groups >= 0
    same = groups[:, :, None] == groups[:, None, :]
    prior = torch.where(valid, prior, 0)
    native = torch.where(valid, native, 0)
    physical = torch.where(valid, physical, 0)
    common = native if sigma is None else familiar(prior, native, physical, same, sigma)
    total = prior + physical
    within = total - alpha * common

    def normalizer(logits):
        return logits[:, None, :].masked_fill(~same, -torch.inf).logsumexp(-1)

    shift = normalizer(total - beta * native) - normalizer(within)
    return (within + shift).masked_fill(~valid, -torch.inf)


class Reader(cooperative_cleavage.Reader):
    """Calibrate the shared input evidence in the same objective as bond chemistry."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown native response")
        super().__init__("like")
        self.arm = arm
        if arm in ("scalar", "conditional"):
            self.overlap = nn.Parameter(torch.zeros(2))
        if arm == "conditional":
            self.log_bandwidth = nn.Parameter(torch.zeros(()))

    def parameters_for_price(self):
        a, b = (self.overlap * 4).sigmoid().unbind()
        # A smooth scale in [exp(-3), exp(3)] with unit initial bandwidth.
        sigma = (3 * self.log_bandwidth.tanh()).exp() if self.arm == "conditional" else None
        return a, b, sigma

    def calibration(self) -> list[float]:
        if self.arm == "angular":
            return [0.0, 0.0, 0.0]
        if self.arm == "half":
            return [0.5, 0.5, 0.0]
        with torch.no_grad():
            return [0.0 if x is None else x.item() for x in self.parameters_for_price()]

    def price(self, prior, native, physical, groups):
        if self.arm == "angular":
            return prior + physical
        if self.arm == "half":
            return (prior + physical) - 0.5 * native
        return adjust(prior, native, physical, groups, *self.parameters_for_price())
