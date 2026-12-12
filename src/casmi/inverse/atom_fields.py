"""Deterministic lookup and adjoint for nine disjoint per-atom vocabularies."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _lookup(IDS, WEIGHT, OUT, ROWS: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    d = tl.arange(0, 16)
    ix = tl.load(IDS + i, i < ROWS, other=0) + (i % 9) * 32
    x = tl.load(WEIGHT + ix[:, None] * 16 + d[None, :], i[:, None] < ROWS, other=0.0)
    tl.store(OUT + i[:, None] * 16 + d[None, :], x, i[:, None] < ROWS)


@triton.jit
def _adjoint(IDS, GRAD, PART, ROWS: tl.constexpr, B: tl.constexpr):
    block = tl.program_id(0)
    i = (block // 9 * B + tl.arange(0, B)) * 9 + block % 9
    cls = tl.arange(0, 32)
    d = tl.arange(0, 16)
    ix = tl.load(IDS + i, i < ROWS, other=-1)
    g = tl.load(GRAD + i[:, None] * 16 + d[None, :], i[:, None] < ROWS, other=0.0)
    indicators = (cls[:, None] == ix[None, :]).to(g.dtype)
    sums = tl.dot(indicators, g, input_precision="ieee")
    tl.store(PART + (block * 32 + cls[:, None]) * 16 + d[None, :], sums)


class _Fields(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, weight, dtype):
        rows = ids.numel()
        out = weight.new_empty((*ids.shape[:-1], 144), dtype=dtype)
        _lookup[(triton.cdiv(rows, 128),)](ids, weight, out, rows, 128, num_warps=4)
        ctx.save_for_backward(ids)
        ctx.dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        tiles = triton.cdiv(ids.numel() // 9, 128)
        partial = grad.new_empty((tiles, 288, 16), dtype=torch.float32)
        _adjoint[(tiles * 9,)](ids, grad.contiguous(), partial, ids.numel(), 128, num_warps=1)
        return None, partial.sum(0).to(ctx.dtype), None


def lookup(atom, weight):
    """Return [N,L,144] matching the dtype consumed by the subsequent linear layer.

    Input is the authenticated graph batch atom field. Each category in [0,32).
    """
    if atom.shape[-1] != 9 or weight.shape != (288, 16) or atom.device != weight.device:
        raise ValueError("wrong atom categories")
    device = atom.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else weight.dtype
    if atom.is_cuda and atom.numel() and dtype in (torch.float32, torch.bfloat16, torch.float16):
        return _Fields.apply(atom.contiguous(), weight.contiguous(), dtype)
    ix = atom + 32 * torch.arange(9, device=atom.device)
    return F.embedding(ix, weight).flatten(-2).to(dtype)
