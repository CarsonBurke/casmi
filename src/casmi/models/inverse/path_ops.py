"""Differentiable many-to-one message operations on compact event addresses.

A 1-D vector of row indices is a gather, not an arbitrary indexed slice.
Choosing this operation explicitly avoids aten.index_put in the adjoint.
The reduction returning messages to repeated endpoints is accumulated in
FP32 even for BF16 hidden states. All operations support CUDA graph capture.
"""

from __future__ import annotations

import torch
from torch import Tensor


class _LowPrecisionGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, address):
        ctx.rows = len(source)
        ctx.save_for_backward(address)
        return source.index_select(0, address)

    @staticmethod
    def backward(ctx, gradient):
        (address,) = ctx.saved_tensors
        values = gradient.float()
        result = values.new_zeros((ctx.rows, *values.shape[1:]))
        result.index_add_(0, address, values)
        return result.to(gradient.dtype), None


def gather(source: Tensor, address: Tensor) -> Tensor:
    """Read rows, with at least FP32 precision in the repeated-address adjoint."""
    if address.ndim != 1:
        raise ValueError("expected one row address per message")
    address = address.contiguous()
    if source.dtype in (torch.float16, torch.bfloat16) and source.requires_grad and torch.is_grad_enabled():
        return _LowPrecisionGather.apply(source, address)
    return source.index_select(0, address)


def pair_sum(source: Tensor, link: Tensor) -> Tensor:
    """Sum incoming directed endpoint states, preserving their two gradients."""
    if link.ndim != 2 or link.size(1) != 2:
        raise ValueError("expected two directed links per event")
    a, b = link.unbind(1)
    return gather(source, a) + gather(source, b)


def pool(address: Tensor, value: Tensor, rows: int, weight: Tensor | None = None) -> Tensor:
    """Sum posterior-weighted messages at a peak or endpoint, accumulating in FP32."""
    if address.ndim != 1 or value.ndim not in (1, 2) or len(value) != len(address):
        raise ValueError("inconsistent event addresses and messages")
    data = value.float()
    if weight is not None:
        if weight.shape != address.shape:
            raise ValueError("expected one posterior weight per event")
        weight = weight.float()
        data = data * (weight if data.ndim == 1 else weight[:, None])
    return data.new_zeros((rows, *data.shape[1:])).index_add_(0, address.contiguous(), data)
