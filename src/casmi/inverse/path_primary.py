"""Vector messages and scalar reductions for the first-step chemical partition.

A long tail of dummy hits often points to the first valid row. Backprop
through all slots normally. For atomic sums skip just the zero increments,
which includes the dummy tail and any deliberately withheld channels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from casmi.inverse import cleavage, path_fused, path_kernels


@triton.jit
def _sum(KEY, MASS, OUT, N, R, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(KEY + x, x < N, 0)
    delta = tl.load(MASS + x, x < N, 0.0)
    valid = (row >= 0) & (row < R)
    delta = tl.where(valid, delta, float("nan"))
    tl.atomic_add(OUT + tl.where(valid, row, 0), delta, mask=delta != 0, sem="relaxed")


def _add(key, value, rows):
    out = value.new_zeros(rows)
    if (
        not value.is_cuda
        or not len(key)
        or not rows
        or torch.are_deterministic_algorithms_enabled()
        or torch.is_grad_enabled()
    ):
        return out.index_add_(0, key, value)
    with torch.cuda.device(value.device):
        _sum[(triton.cdiv(len(value), 512),)](key, value.contiguous(), out, len(key), rows, 512)
    return out


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, key):
        ctx.save_for_backward(key)
        ctx.rows = len(x)
        return x.index_select(0, key)

    @staticmethod
    def backward(ctx, dy):
        (key,) = ctx.saved_tensors
        return _add(key, dy, ctx.rows), None


class _Write(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, x, rows):
        ctx.save_for_backward(key)
        return _add(key, x, rows)

    @staticmethod
    def backward(ctx, dy):
        (key,) = ctx.saved_tensors
        return None, dy.index_select(0, key), None


def _check(key, x):
    if (
        key.ndim != 1
        or x.ndim != 1
        or x.device != key.device
        or key.dtype not in (torch.int32, torch.int64)
        or x.dtype != torch.float32
    ):
        raise ValueError("expected FP32 scalars and integral addresses on one device")


def read(x: Tensor, key: Tensor):
    """Read scalar FP32 rates and skip exact zero increments in their adjoint."""
    _check(key, x)
    return _Read.apply(x, key.contiguous())


def pool(key: Tensor, x: Tensor, rows: int):
    """Sum scalar FP32 messages. Zero-valued messages have ordinary gradients."""
    _check(key, x)
    if len(key) != len(x):
        raise ValueError("expected one address per scalar")
    return _Write.apply(key.contiguous(), x, rows)


class Reader(path_fused.Reader):
    def primary(self, batch, state, width, peaks, marks):
        b = batch
        count = len(peaks) * width
        log_rate = self.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
        per_bond = rate.view(-1, 2).sum(1) * b.cut_live
        integral = pool(b.candidate, per_bond, count)
        side = 2 * b.edge + b.hit[:, 2].int()
        key = b.candidate.index_select(0, b.edge) * peaks.size(1) + b.hit[:, 0].int()
        path = self.observation(marks) + path_kernels.gather(self.context(state), side)
        scale = read(rate, side) * b.hit_live * 64

        def weights(hidden):
            val = scale * (5 * (self.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
            return val, pool(key, val, count * peaks.size(1))

        hidden = F.silu(path)
        mass, visible = weights(hidden)
        assigned = mass / (1 + read(visible, key))
        sent = self.send(hidden).float() * assigned[:, None]
        pooled = path_kernels.pool(side, sent, len(rate))
        same = path_kernels.gather(pooled, side) - sent
        opposite = path_kernels.gather(pooled, side ^ 1)
        message = torch.cat((same, opposite), -1)
        _, total = weights(F.silu(path + self.receive(message).tanh()))
        edge = self.first_pair(state)
        if self.coupled:
            inherited = torch.cat((pooled, pooled.view(-1, 2, cleavage.MESSAGE).flip(1).flatten(0, 1)), 1)
            inherited = self.inherited(inherited).tanh()
        else:
            inherited = None
        return integral, total, edge, inherited
