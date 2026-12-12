"""Vectorized row reads and posterior message reductions for directed paths.

The address space is the already-verified cut, peak or endpoint table.
Dense payloads may have independent residual consumers. Gradients are
accumulated at repeated addresses in FP32. Two passes for a pair's two
incoming messages are fused, but the BF16 adjoints round independently
before the two branches merge, just like the released reader.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from casmi.inverse import path_ops


@triton.jit
def _read(X, INDEX, Y, WEIGHT, VALUE, DW, R, E, D: tl.constexpr, B: tl.constexpr, K: tl.constexpr):
    """Unweighted gather or backward through a posterior-weighted sum."""
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    live = row < E
    dest = row[:, None] * D + col[None, :]
    state = tl.full((B, D), 0.0, tl.float32)
    for j in tl.static_range(K):
        key = tl.load(INDEX + row * K + j, live, 0)
        valid = live & (key >= 0) & (key < R)
        src = key[:, None] * D + col[None, :]
        # Fault malformed producers in the usual nonfinite-output guard.
        state += tl.load(X + src, valid[:, None], float("nan")).to(tl.float32)
    if WEIGHT is not None:
        w = tl.load(WEIGHT + row, live, 0.0).to(tl.float32)
        x = tl.load(VALUE + dest, live[:, None], 0.0).to(tl.float32)
        tl.store(DW + row, tl.sum(state * x, 1), live)
        state = state * w[:, None]
    tl.store(Y + dest, state, live[:, None])


@triton.jit
def _scatter(X, INDEX, Y, WEIGHT, R, E, D: tl.constexpr, B: tl.constexpr, K: tl.constexpr):
    """Return each message to its linked rows, skipping exact zeros in padded tails."""
    row = tl.program_id(0) * B + tl.arange(0, B)
    col = tl.arange(0, D)
    live = row < E
    src = row[:, None] * D + col[None, :]
    val = tl.load(X + src, live[:, None], 0.0).to(tl.float32)
    if WEIGHT is not None:
        val *= tl.load(WEIGHT + row, live, 0.0).to(tl.float32)[:, None]
    for j in tl.static_range(K):
        key = tl.load(INDEX + row * K + j, live, 0)
        valid = (key >= 0) & (key < R)
        dst = (j * R + tl.where(valid, key, 0))[:, None] * D + col[None, :]
        value = tl.where(valid[:, None], val, float("nan"))
        tl.atomic_add(Y + dst, value, mask=live[:, None] & (value != 0), sem="relaxed")


@triton.jit
def _merge(X, Y, M, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(X + idx, idx < M, 0.0).to(Y.dtype.element_ty)
    b = tl.load(X + M + idx, idx < M, 0.0).to(Y.dtype.element_ty)
    tl.store(Y + idx, a.to(tl.float32) + b.to(tl.float32), idx < M)


def _dispatch(x, index, rows):
    return (
        x.is_cuda
        and x.ndim == 2
        and x.size(1) in (8, 16, 32)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.is_contiguous()
        and index.dtype in (torch.int32, torch.int64)
        and index.device == x.device
        and len(index) > 0
        and 0 < rows < (2**30 // x.size(1))
        and len(index) < (2**30 // x.size(1))
    )


def _gather(x, index, out, k, weight=None, value=None, dw=None):
    d = x.size(1)
    b = 2048 // d
    with torch.cuda.device(x.device):
        _read[(triton.cdiv(len(index), b),)](
            x, index, out, weight, value, dw, len(x), len(index), d, b, k, num_warps=4
        )


def _pool(x, index, rows, k, weight=None):
    d = x.size(1)
    b = 2048 // d
    out = x.new_zeros((k * rows, d), dtype=torch.float32)
    with torch.cuda.device(x.device):
        _scatter[(triton.cdiv(len(x), b),)](x, index, out, weight, rows, len(x), d, b, k, num_warps=4)
    return out


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index, k):
        y = x.new_empty(len(index), x.size(1))
        ctx.rows, ctx.k = len(x), k
        ctx.save_for_backward(index)
        _gather(x, index, y, k)
        return y

    @staticmethod
    def backward(ctx, gradient):
        (index,) = ctx.saved_tensors
        if torch.are_deterministic_algorithms_enabled() or torch.is_grad_enabled():
            # Support exact deterministic and higher-order differentiation.
            value = gradient.float()
            dx = None
            for key in index.view(-1, ctx.k).unbind(1):
                part = value.new_zeros((ctx.rows, value.size(1)))
                part.index_add_(0, key.contiguous(), value)
                g = part.to(gradient.dtype)
                dx = g if dx is None else dx + g
            return dx, None, None
        branches = _pool(gradient.contiguous(), index, ctx.rows, ctx.k)
        if ctx.k == 1:
            return branches.to(gradient.dtype), None, None
        result = gradient.new_empty(ctx.rows, gradient.size(1))
        with torch.cuda.device(gradient.device):
            _merge[(triton.cdiv(result.numel(), 1024),)](branches, result, result.numel(), 1024)
        return result, None, None


class _Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index, rows, weight):
        ctx.dtype = x.dtype
        ctx.save_for_backward(index, x if weight is not None else None, weight)
        return _pool(x, index, rows, 1, weight)

    @staticmethod
    def backward(ctx, gradient):
        index, x, weight = ctx.saved_tensors
        if torch.is_grad_enabled():
            gathered = path_ops.gather(gradient, index)
            if weight is None:
                return gathered.to(ctx.dtype), None, None, None
            return (
                (gathered * weight.float()[:, None]).to(ctx.dtype),
                None,
                None,
                (gathered * x.float()).sum(1).to(weight.dtype),
            )
        dx = gradient.new_empty((len(index), gradient.size(1)), dtype=ctx.dtype)
        dw = None if weight is None else torch.empty_like(weight)
        _gather(gradient.contiguous(), index, dx, 1, weight, x, dw)
        return dx, None, None, dw


def gather(source: Tensor, address: Tensor) -> Tensor:
    """Read scalar or vector messages from endpoints or candidate/peak rows."""
    if address.ndim != 1 or not _dispatch(source, address, len(source)):
        return path_ops.gather(source, address)
    return _Gather.apply(source, address.contiguous(), 1)


def pair_sum(source: Tensor, link: Tensor) -> Tensor:
    """Add both incoming messages, keeping distinct adjoints until the final sum."""
    if link.ndim != 2 or link.size(1) != 2 or not _dispatch(source, link, len(source)):
        return path_ops.pair_sum(source, link)
    return _Gather.apply(source, link.contiguous(), 2)


def pool(address: Tensor, value: Tensor, rows: int, weight: Tensor | None = None) -> Tensor:
    """FP32 posterior weighting and reduction from events to rows."""
    if (
        address.ndim != 1
        or len(address) != len(value)
        or not _dispatch(value, address, rows)
        or torch.are_deterministic_algorithms_enabled()
        or (
            weight is not None
            and (
                weight.shape != address.shape
                or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or weight.device != value.device
            )
        )
    ):
        return path_ops.pool(address, value, rows, weight)
    w = None if weight is None else weight.contiguous()
    return _Pool.apply(value, address.contiguous(), rows, w)
