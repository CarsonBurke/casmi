"""Typed native edges to symmetric dense adjacency, with sparse deterministic weight gradients.

Requires a simple undirected graph, one record per edge, nonzero codes 1..16.
Use the atom_context_store contract. Row zero is hardwired to zero.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


def reference(g, weight, dtype):
    n, L = g.valid.shape
    address = (g.src * L + g.dst).long()
    types = g.bond.new_zeros(n, L * L).scatter_(1, address, g.bond).view(n, L, L)
    ids = types + types.transpose(1, 2)
    x = F.embedding(ids, weight, padding_idx=0)
    return x.masked_fill((ids == 0)[..., None], 0).permute(0, 3, 1, 2).to(dtype)


@triton.jit
def _links(
    SRC,
    DST,
    TYPE,
    WEIGHT,
    MATRIX,
    PART,
    L: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    r = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    head = tl.arange(0, BLOCK_H)
    at = r * E + e
    code = tl.load(TYPE + at, e < E, other=0)
    live = (code[:, None] > 0) & (head[None, :] < H)
    src = tl.load(SRC + at, e < E, other=0)
    dst = tl.load(DST + at, e < E, other=0)
    base = MATRIX + r * S0 + head[None, :] * S1
    fwd = base + (src * S2 + dst * S3)[:, None]
    rev = base + (dst * S2 + src * S3)[:, None]
    if BACKWARD:
        total = tl.load(fwd, live, other=0.0).to(tl.float32) + tl.load(rev, live, other=0.0).to(tl.float32)
        for i in tl.static_range(1, 17):
            per_graph = tl.sum(tl.where(code[:, None] == i, total, 0.0), 0)
            tl.store(PART + (r * 16 + i - 1) * H + head, per_graph, head < H)
    else:
        value = tl.load(WEIGHT + code[:, None] * H + head[None, :], live, other=0.0)
        tl.store(fwd, value, live)
        tl.store(rev, value, live)


def _launch(src, dst, code, weight, dense, part):
    n, h, L, _ = dense.shape
    E = code.size(1)
    _links[(n,)](
        src,
        dst,
        code,
        weight,
        dense,
        part,
        L,
        h,
        E,
        *dense.stride(),
        triton.next_power_of_2(E),
        triton.next_power_of_2(h),
        part is not None,
        num_warps=2 if E <= 128 else 4,
    )


class _Links(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, dst, code, weight, L, dtype):
        result = torch.zeros((len(src), weight.size(1), L, L), device=src.device, dtype=dtype)
        _launch(src, dst, code, weight, result, None)
        ctx.save_for_backward(src, dst, code)
        ctx.dtype = weight.dtype
        return result

    @staticmethod
    def backward(ctx, grad):
        src, dst, code = ctx.saved_tensors
        partial = grad.new_empty((len(grad), 16, grad.size(1)), dtype=torch.float32)
        _launch(src, dst, code, None, grad, partial)
        return None, None, None, F.pad(partial.sum(0), (0, 0, 1, 0)).to(ctx.dtype), None, None


def adjacency(g, weight, dtype):
    """[17,H] bond weights and native graph batch → [N,H,L,L], cast once."""
    n, L = g.valid.shape
    if (
        weight.ndim != 2
        or weight.size(0) != 17
        or weight.device != g.valid.device
        or any(x.device != weight.device or x.shape != (n, 2 * L) for x in (g.src, g.dst, g.bond))
    ):
        raise ValueError("invalid bond table or adjacency shape")
    if not weight.is_cuda or not n or not 0 < L <= 128 or not 0 < weight.size(1) <= 16:
        return reference(g, weight, dtype)
    return _Links.apply(
        g.src.contiguous(), g.dst.contiguous(), g.bond.contiguous(), weight.contiguous(), L, dtype
    )
