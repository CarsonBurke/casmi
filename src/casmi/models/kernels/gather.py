from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _segmented_add(seg_a, val_a, seg_b, val_b):
    return seg_b, tl.where(seg_a == seg_b, val_a + val_b, val_b)


@triton.jit(do_not_specialize=("nnz", "rows"))
def _block_sums_kernel(grad, perm, keys, offsets, out, partial, nnz, rows, F, stride_g, stride_o, K,
                       BLOCK: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    fmask = cols < F
    i = tl.arange(0, BLOCK)
    k = b * BLOCK + i
    kmask = k < nnz
    seg = tl.minimum(tl.maximum(tl.load(keys + k, mask=kmask, other=rows), -1), rows).to(tl.int32)
    nxt = tl.minimum(tl.maximum(tl.load(keys + k + 1, mask=k + 1 < nnz, other=rows), -1), rows).to(tl.int32)
    src = tl.load(perm + k, mask=kmask, other=0).to(tl.int64) // K
    val = tl.load(grad + src[:, None] * stride_g + cols[None, :], mask=kmask[:, None] & fmask[None, :],
                  other=0.0).to(tl.float32)
    _, acc = tl.associative_scan((tl.broadcast_to(seg[:, None], (BLOCK, BLOCK_F)), val), 0, _segmented_add)
    in_range = kmask & (seg >= 0) & (seg < rows)
    last = in_range & ((seg != nxt) | (i == BLOCK - 1))
    n = tl.where(in_range, seg, 0)
    lo = tl.load(offsets + n, mask=in_range, other=0)
    hi = tl.load(offsets + n + 1, mask=in_range, other=0)
    first_k = b * BLOCK
    complete = (lo >= first_k) & (hi <= first_k + BLOCK)
    which = tl.where(lo <= first_k, 0, 1)
    m2 = fmask[None, :]
    tl.store(out + n.to(tl.int64)[:, None] * stride_o + cols[None, :], acc.to(out.dtype.element_ty),
             mask=(last & complete)[:, None] & m2)
    tl.store(partial + ((b * 2 + which).to(tl.int64) * F)[:, None] + cols[None, :], acc,
             mask=(last & ~complete)[:, None] & m2)


@triton.jit(do_not_specialize=("rows",))
def _block_finish_kernel(keys, offsets, out, partial, rows, F, stride_o, BLOCK: tl.constexpr, BLOCK_F: tl.constexpr,
                         BLOCK_B: tl.constexpr):
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    fmask = cols < F
    first_k = b * BLOCK
    n = tl.minimum(tl.maximum(tl.load(keys + first_k), -1), rows).to(tl.int32)
    if (n >= 0) & (n < rows):
        lo = tl.load(offsets + n)
        hi = tl.load(offsets + n + 1)
        b0 = lo // BLOCK
        b1 = (hi - 1) // BLOCK
        if (b0 < b) & (b1 == b):
            which = tl.where(lo == b0 * BLOCK, 0, 1)
            acc = tl.load(partial + (b0 * 2 + which).to(tl.int64) * F + cols, mask=fmask, other=0.0)
            j = tl.arange(0, BLOCK_B)
            tile = tl.zeros((BLOCK_B, BLOCK_F), tl.float32)
            for c in tl.range(b0 + 1, b1 + 1, BLOCK_B, loop_unroll_factor=8):
                bb = c + j
                tile += tl.load(partial + ((bb * 2).to(tl.int64) * F)[:, None] + cols[None, :],
                                mask=(bb <= b1)[:, None] & fmask[None, :], other=0.0)
            tl.store(out + n.to(tl.int64) * stride_o + cols, (acc + tl.sum(tile, 0)).to(out.dtype.element_ty),
                     mask=fmask)


_BLOCK = 64


@triton_op("casmi::segment_sum", mutates_args={})
def segment_sum(grad: torch.Tensor, idx: torch.Tensor, rows: int, presorted: bool = False) -> torch.Tensor:
    if grad.dim() != 2 or idx.shape[0] != grad.shape[0] or idx.dim() not in (1, 2):
        raise ValueError(f"segment_sum needs grad (M, F) and idx (M,) or (M, K), not {tuple(grad.shape)} and {tuple(idx.shape)}")
    grad = grad.contiguous()
    K = 1 if idx.dim() == 1 else idx.shape[1]
    if presorted:
        if K != 1:
            raise ValueError("presorted needs idx (M,)")
        keys, perm = idx.contiguous(), torch.arange(idx.shape[0], device=idx.device)
    else:
        keys, perm = torch.sort(idx.reshape(-1), stable=True)
    offsets = torch.searchsorted(keys, torch.arange(rows + 1, device=idx.device, dtype=keys.dtype))
    nnz, F = keys.shape[0], grad.shape[1]
    blocks = triton.cdiv(nnz, _BLOCK)
    out = torch.zeros(rows, F, device=grad.device, dtype=grad.dtype)
    partial = torch.empty(blocks, 2, F, device=grad.device, dtype=torch.float32)
    block_f = min(64, triton.next_power_of_2(F))
    if blocks:
        grid = (blocks, triton.cdiv(F, block_f))
        wrap_triton(_block_sums_kernel)[grid](
            grad, perm, keys, offsets, out, partial, nnz, rows, F, grad.stride(0), out.stride(0), K,
            BLOCK=_BLOCK, BLOCK_F=block_f)
        wrap_triton(_block_finish_kernel)[grid](
            keys, offsets, out, partial, rows, F, out.stride(0), BLOCK=_BLOCK, BLOCK_F=block_f, BLOCK_B=16)
    return out


@segment_sum.register_fake
def _segment_sum_fake(grad: torch.Tensor, idx: torch.Tensor, rows: int, presorted: bool = False) -> torch.Tensor:
    return grad.new_empty((rows, grad.shape[1]))


@segment_sum.register_kernel("cpu")
def _segment_sum_cpu(grad: torch.Tensor, idx: torch.Tensor, rows: int, presorted: bool = False) -> torch.Tensor:
    if presorted and (idx.dim() != 1 or bool((idx[1:] < idx[:-1]).any())):
        raise ValueError("presorted idx must be (M,) and nondecreasing")
    flat = idx.reshape(-1)
    src = grad.float().repeat_interleave(1 if idx.dim() == 1 else idx.shape[1], 0)
    keep = (flat >= 0) & (flat < rows)
    return torch.zeros(rows, grad.shape[1], dtype=torch.float32).index_add_(0, flat[keep], src[keep]).to(grad.dtype)


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, idx: torch.Tensor, presorted: bool) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.rows, ctx.presorted = x.shape[0], presorted
        if idx.dim() == 1:
            return x.index_select(0, idx)
        return x.index_select(0, idx.reshape(-1)).view(*idx.shape, *x.shape[1:]).sum(1)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (idx,) = ctx.saved_tensors
        flat = grad.reshape(grad.shape[0], math.prod(grad.shape[1:]))
        return segment_sum(flat, idx, ctx.rows, ctx.presorted).view(ctx.rows, *grad.shape[1:]), None, None


def gather(x: torch.Tensor, idx: torch.Tensor, presorted: bool = False) -> torch.Tensor:
    return _Gather.apply(x, idx, presorted)


class _SegmentPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, idx: torch.Tensor, rows: int, presorted: bool) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.rows = rows
        return segment_sum(x, idx, rows, presorted)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (idx,) = ctx.saved_tensors
        inside = (idx >= 0) & (idx < ctx.rows)
        return grad.index_select(0, idx.clamp(0, ctx.rows - 1)) * inside[:, None].to(grad.dtype), None, None, None


def segment_pool(x: torch.Tensor, idx: torch.Tensor, rows: int, presorted: bool = False) -> torch.Tensor:
    return _SegmentPool.apply(x, idx, rows, presorted)


def segment_amax(x: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    x = x.detach()
    out = torch.full((rows, *x.shape[1:]), -torch.inf, device=x.device, dtype=x.dtype)
    out = out.scatter_reduce(0, idx.view(-1, *([1] * (x.dim() - 1))).expand_as(x), x, "amax")
    return torch.where(torch.isfinite(out), out, 0.0)


def _keep(mask: torch.Tensor | None, out: torch.Tensor, dim: int) -> torch.Tensor:
    if mask is None:
        return out
    shape = [1] * out.dim()
    shape[dim] = -1
    return torch.where(mask.view(shape), out, 0.0)


class _InjectiveGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, inv, keep, inv_keep, dim):
        ctx.save_for_backward(idx, inv, keep, inv_keep)
        ctx.dim = dim
        return _keep(keep, x.index_select(dim, idx), dim)

    @staticmethod
    def backward(ctx, grad):
        idx, inv, keep, inv_keep = ctx.saved_tensors
        back = (idx, None) if inv is None else (inv, idx)
        return injective_gather(grad, *back, inv_keep, keep, ctx.dim), None, None, None, None, None


def injective_gather(x: torch.Tensor, idx: torch.Tensor, inv: torch.Tensor | None,
                     keep: torch.Tensor | None = None, inv_keep: torch.Tensor | None = None,
                     dim: int = 0) -> torch.Tensor:
    return _InjectiveGather.apply(x, idx, inv, keep, inv_keep, dim)
