"""A norm-preserving rotation of AdamW's hidden chemical matrix updates.

The factor reader adds the projections of two endpoint roles. Its sensitivity
is governed by a horizontal concatenation of those maps, though nn.Linear
stores them in a vertical stack. The polar map acts on that effective matrix.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from casmi.optim import polar_express

# Each entry describes a matrix on the concatenated inputs of one preactivation.
# A repeated endpoint map has one slice per directed role.
GROUPS = (
    ("root",),
    ("ring_root",),
    ("observation", "context"),
    ("send",),
    ("receive",),
    ("chemical",),
    ("first_pair",),
    ("product", "mark"),
    ("transition",),
)
ROWS = 32
COLS = 96
DECAY = 0.025


def rotate(delta: Tensor) -> Tensor:
    """Follow the angular bisector while preserving each adaptive step's length."""
    direction = polar_express(delta).float()

    def norm(x):
        return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)

    def match(direction, length):
        # An untrained projection can receive an identically zero gradient.
        return direction * (length / norm(direction).clamp_min(torch.finfo(torch.float32).tiny))

    length = norm(delta)
    return match(delta + match(direction, length), length)


class ChemicalMaps:
    """Views into a common padded bank. All shape and identity checks happen before capture."""

    def __init__(self, net: nn.Module):
        params = dict(net.named_parameters())
        matrices = []
        for row, names in enumerate(GROUPS):
            col = 0
            height = None
            for name in names:
                weight = params[name + ".weight"]
                blocks = 2 if name in ("root", "ring_root") else 1
                h, width = weight.shape
                if h % blocks or weight.dtype != torch.float32 or not weight.requires_grad:
                    raise ValueError("expected FP32 role weights")
                h //= blocks
                if height is not None and height != h:
                    raise ValueError("inconsistent output width of additive projections")
                height = h
                for block in range(blocks):
                    matrices.append(
                        (weight, slice(block * h, (block + 1) * h), row, h, slice(col, col + width))
                    )
                    col += width
                if h > ROWS or col > COLS:
                    raise ValueError("unexpected chemistry bank shape")
        self.maps = matrices
        self.before = matrices[0][0].new_zeros((len(GROUPS), ROWS, COLS))
        self.after = torch.zeros_like(self.before)

    @torch.no_grad()
    def snapshot(self, dst: Tensor | None = None, *, gradients: bool = False) -> Tensor:
        if dst is None:
            dst = torch.zeros_like(self.before)
        for weight, section, row, h, cols in self.maps:
            x = weight.grad if gradients else weight
            if x is None:
                raise RuntimeError("untrained map in the chemistry bank")
            dst[row, :h, cols].copy_(x[section])
        return dst

    @torch.no_grad()
    def step(self, optimizer: torch.optim.AdamW, lr: Tensor) -> None:
        """Rotate just the adaptive component of a fused AdamW step, preserving its state."""
        self.snapshot(self.before)
        optimizer.step()
        self.snapshot(self.after)
        delta = self.after - self.before * (1 - DECAY * lr)
        adjustment = rotate(delta) - delta
        for weight, section, row, h, cols in self.maps:
            weight[section].add_(adjustment[row, :h, cols])
