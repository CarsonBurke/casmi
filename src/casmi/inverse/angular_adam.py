"""Captured AdamW with a polar rotation in the coordinates of hidden chemical maps.

Pass the model and a scalar learning-rate tensor to AngularAdamW. Write the
next rate into that tensor before each step, including during CUDA replay.
The default groups cover both the factor and cooperative cleavage readers.
Only named hidden linear maps receive the rotation. Biases, reliability
networks, output heads and competitive role logits keep the AdamW update.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from casmi import optim
from casmi.inverse import cleavage_dynamics as dynamics

# Pin these modules along with this one when signing a training contract.
DEPENDENCIES = (dynamics, optim)
FACTOR = dynamics.GROUPS
GEOMETRY = (*FACTOR, ("graph.label",), ("graph.pass_through",), ("directed",), ("arc",), ("segment",))


def learning_rates(n: int) -> np.ndarray:
    """Match the measured angular trajectory over a full fit. Profile a prefix of it."""
    if n <= 0:
        raise ValueError("expected a positive number of updates")
    step = np.arange(1, n + 1) / n
    phase = np.maximum(1 - 4 * (1 - step), 0.0)
    amplitude = np.where(step < 0.04, step / 0.04, 0.55 + 0.45 * np.cos(np.pi * phase))
    return (0.0025 * amplitude).astype(np.float32)


class _Maps(dynamics.ChemicalMaps):
    """Keep 40314's original bank layout and append any new independent maps."""

    def __init__(self, net, groups):
        super().__init__(net)
        groups = tuple(groups)
        if groups[: len(FACTOR)] != FACTOR:
            raise ValueError("missing the measured factor maps")
        extra = groups[len(FACTOR) :]
        if not extra:
            return
        params = dict(net.named_parameters())
        seen = {id(w) for w, *_ in self.maps}
        rows, cols = dynamics.ROWS, dynamics.COLS
        for row, names in enumerate(extra, start=len(FACTOR)):
            height = None
            offset = 0
            if not names:
                raise ValueError("empty chemical map")
            for name in names:
                w = params.get(name + ".weight")
                if (
                    w is None
                    or id(w) in seen
                    or w.ndim != 2
                    or not w.requires_grad
                    or w.dtype != torch.float32
                ):
                    raise ValueError(f"missing, repeated or invalid hidden matrix {name}")
                h, width = w.shape
                if (height is not None and height != h) or min(h, width) < 2:
                    raise ValueError("expected matching hidden projections")
                height = h
                seen.add(id(w))
                self.maps.append((w, slice(0, h), row, h, slice(offset, offset + width)))
                offset += width
                rows, cols = max(rows, h), max(cols, offset)
        self.before = self.before.new_zeros((len(groups), rows, cols))
        self.after = torch.zeros_like(self.before)


class AngularAdamW(torch.optim.AdamW):
    """Single-device AdamW for cleavage readers with one fixed set of active maps.

    Use one FP32 rate tensor, one parameter group and no loss scaling. A
    missing gradient on a selected map is an error. Other parameters may
    be frozen. The AdamW state dict contains all persistent moment state.
    """

    def __init__(self, net: nn.Module, lr: Tensor, *, groups=None):
        if lr.ndim != 0 or lr.dtype != torch.float32 or lr.requires_grad:
            raise ValueError("expected a non-differentiable FP32 scalar rate")
        if any(p.device != lr.device for p in net.parameters()):
            raise ValueError("expected all weights on the rate device")
        if groups is None:
            groups = GEOMETRY if hasattr(net, "graph") else FACTOR
        self.maps = _Maps(net, groups)
        super().__init__(
            net.parameters(),
            lr=lr,
            betas=(0.9, 0.98),
            weight_decay=dynamics.DECAY,
            fused=True,
            capturable=lr.is_cuda,
        )

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("expected a completed backward pass")
        (group,) = self.param_groups
        if group["weight_decay"] != dynamics.DECAY or not isinstance(group["lr"], Tensor):
            raise ValueError("changed decay or learning-rate convention")
        if any(weight.grad is None for weight, *_ in self.maps.maps):
            raise RuntimeError("inactive chemical map in the angular update")
        self.maps.step(super(), group["lr"])
