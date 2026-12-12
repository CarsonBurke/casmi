"""A compact Jacobian for a whole-slate forward value.

Rows follow the already drawn label-blind mask in bag and candidate order.
We keep the judge's full activation. Only gradients entering the sampled
physical model and the optional importance factors need these coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


class _SampledValue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, exact, sampled, rows, compact, weight):
        ctx.save_for_backward(rows, compact, weight)
        ctx.shape = sampled.shape
        return exact

    @staticmethod
    def backward(ctx, grad):
        rows, compact, weight = ctx.saved_tensors
        selected = grad.flatten(0, 1).index_select(0, rows)
        if weight is not None:
            selected = selected * weight.view(-1, *([1] * (selected.ndim - 1)))
        if compact is not None:
            # Unequal bag lengths. Never backpropagate through a padding slot.
            selected = selected.new_zeros(ctx.shape).flatten(0, 1).index_copy_(0, compact, selected)
        return None, selected.view(ctx.shape), None, None, None


@dataclass(frozen=True)
class SampledGrid:
    """Map original candidate slots to the rows actually computed with grad."""

    width: int
    slots: np.ndarray
    rows: torch.Tensor
    compact: torch.Tensor | None
    weight: torch.Tensor | None

    @classmethod
    def from_mask(cls, selected: np.ndarray, weight_cpu: torch.Tensor | None, device: torch.device):
        slots = np.cumsum(selected, axis=1) - 1
        width = int(slots[:, -1].max()) + 1
        slots[~selected] = -1
        batches, candidates = np.nonzero(selected)
        full = batches * selected.shape[1] + candidates
        rows = torch.from_numpy(full)
        weight = (
            None
            if weight_cpu is None
            else weight_cpu.flatten().index_select(0, rows).to(device, non_blocking=True)
        )
        compact = None
        if len(full) != len(selected) * width:
            local = batches * width + slots[batches, candidates]
            rows, compact = torch.from_numpy(np.stack((full, local))).to(device, non_blocking=True).unbind()
        else:
            rows = rows.to(device, non_blocking=True)
        return cls(width, slots, rows, compact, weight)

    def active(self, sampled: torch.Tensor) -> torch.Tensor:
        flat = sampled.flatten(0, 1)
        return flat if self.compact is None else flat.index_select(0, self.compact)

    def select(self, full: torch.Tensor) -> torch.Tensor:
        """Take the same rows after a reduction whose full input order matters."""
        shape = (full.shape[0], self.width, *full.shape[2:])
        selected = full.flatten(0, 1).index_select(0, self.rows)
        if self.compact is not None:
            selected = full.new_zeros(shape).flatten(0, 1).index_copy_(0, self.compact, selected)
        return selected.view(shape)

    def route(self, exact: torch.Tensor, sampled: torch.Tensor) -> torch.Tensor:
        """Require successful numerical checks before routing any differentiable field."""
        if sampled.requires_grad:
            return _SampledValue.apply(exact, sampled, self.rows, self.compact, self.weight)
        if self.weight is not None:
            return exact
        # Legacy subset mode uses the sampled values for discrete fields.
        return exact.flatten(0, 1).index_copy(0, self.rows, self.active(sampled)).view_as(exact)
