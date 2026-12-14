from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from casmi.core.molgraph import N_BOND_CODES, N_SPD_CODES, SPD_MASKED

N_EXTRA_CODES = 5
TOTAL_CODES = N_SPD_CODES + N_BOND_CODES + N_EXTRA_CODES
assert TOTAL_CODES == 32


@triton.jit(do_not_specialize=("LL",))
def _attn_bias_fwd_kernel(
    pair_ptr, extra_ptr, table_ptr, out_ptr,
    LL, H, stride_t,
    N_SPD: tl.constexpr,
    N_BOND: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    p = tl.program_id(1) * BLOCK_P + tl.arange(0, BLOCK_P)
    pmask = p < LL
    h = tl.arange(0, BLOCK_H)
    hmask = h < H
    off_p = r.to(tl.int64) * LL + p
    code = tl.load(pair_ptr + off_p, mask=pmask, other=MASKED * N_BOND).to(tl.int32)
    spd = code // N_BOND
    bond = code - spd * N_BOND
    masked = spd == MASKED
    spd_safe = tl.where(masked, 0, spd)
    bond_idx = N_SPD + bond
    val = tl.load(
        table_ptr + spd_safe[:, None].to(tl.int64) * stride_t + h[None, :],
        mask=pmask[:, None] & hmask[None, :],
        other=0.0,
    ).to(tl.float32)
    val += tl.load(
        table_ptr + bond_idx[:, None].to(tl.int64) * stride_t + h[None, :],
        mask=pmask[:, None] & hmask[None, :],
        other=0.0,
    ).to(tl.float32)
    if HAS_EXTRA:
        extra = tl.load(extra_ptr + off_p, mask=pmask, other=0).to(tl.int32)
        extra_idx = N_SPD + N_BOND + extra
        val += tl.load(
            table_ptr + extra_idx[:, None].to(tl.int64) * stride_t + h[None, :],
            mask=pmask[:, None] & hmask[None, :],
            other=0.0,
        ).to(tl.float32)
    val = tl.where(masked[:, None], float("-inf"), val)
    out_off = (r.to(tl.int64) * H + h[None, :].to(tl.int64)) * LL + p[:, None].to(tl.int64)
    tl.store(out_ptr + out_off, val.to(out_ptr.dtype.element_ty), mask=pmask[:, None] & hmask[None, :])


@triton.jit(do_not_specialize=("LL",))
def _attn_bias_bwd_kernel(
    grad_ptr, pair_ptr, extra_ptr, partial_ptr,
    LL, H,
    N_SPD: tl.constexpr,
    N_BOND: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    c32 = tl.arange(0, 32)[None, :]
    acc = tl.zeros((32,), dtype=tl.float32)
    pair_base = r.to(tl.int64) * LL
    grad_base = (r.to(tl.int64) * H + h.to(tl.int64)) * LL
    p_ar = tl.arange(0, BLOCK_P)
    for start in range(0, LL, BLOCK_P):
        p = start + p_ar
        pmask = p < LL
        code = tl.load(pair_ptr + pair_base + p, mask=pmask, other=MASKED * N_BOND).to(tl.int32)
        spd = code // N_BOND
        bond = code - spd * N_BOND
        valid = pmask & (spd != MASKED)
        g = tl.load(grad_ptr + grad_base + p, mask=valid, other=0.0).to(tl.float32)
        g = tl.where(valid, g, 0.0)
        hit = (spd[:, None] == c32) | ((N_SPD + bond[:, None]) == c32)
        if HAS_EXTRA:
            extra = tl.load(extra_ptr + pair_base + p, mask=valid, other=0).to(tl.int32)
            hit = hit | ((N_SPD + N_BOND + extra[:, None]) == c32)
        acc += tl.sum(tl.where(hit, g[:, None], 0.0), axis=0)
    out_off = (r.to(tl.int64) * H + h.to(tl.int64)) * 32 + tl.arange(0, 32)
    tl.store(partial_ptr + out_off, acc)


@triton_op("casmi::attn_bias_fwd", mutates_args={})
def _attn_bias_fwd(
    pair_code: torch.Tensor,
    table: torch.Tensor,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    R, L, _ = pair_code.shape
    H = table.shape[1]
    LL = L * L
    pair_c = pair_code.contiguous()
    table_c = table.contiguous()
    has_extra = extra_code is not None
    extra_c = extra_code.contiguous() if has_extra else pair_c
    out = torch.empty((R, H, L, L), device=table.device, dtype=table.dtype)
    if R > 0 and LL > 0 and H > 0:
        block_p = 256
        block_h = triton.next_power_of_2(H)
        grid = (R, triton.cdiv(LL, block_p))
        wrap_triton(_attn_bias_fwd_kernel)[grid](
            pair_c, extra_c, table_c, out,
            LL, H, table_c.stride(0),
            N_SPD=N_SPD_CODES,
            N_BOND=N_BOND_CODES,
            MASKED=SPD_MASKED,
            HAS_EXTRA=has_extra,
            BLOCK_P=block_p,
            BLOCK_H=block_h,
        )
    return out


@_attn_bias_fwd.register_fake
def _attn_bias_fwd_fake(
    pair_code: torch.Tensor,
    table: torch.Tensor,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    R, L, _ = pair_code.shape
    H = table.shape[1]
    return table.new_empty((R, H, L, L))


@_attn_bias_fwd.register_kernel("cpu")
def _attn_bias_fwd_cpu(
    pair_code: torch.Tensor,
    table: torch.Tensor,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    pc = pair_code.long()
    spd, bond = pc // N_BOND_CODES, pc % N_BOND_CODES
    masked = spd == SPD_MASKED
    spd_safe = torch.where(masked, 0, spd)
    val = table[spd_safe] + table[N_SPD_CODES + bond]
    if extra_code is not None:
        val = val + table[N_SPD_CODES + N_BOND_CODES + extra_code.long()]
    return val.permute(0, 3, 1, 2).masked_fill(masked[:, None], -torch.inf).contiguous()


@triton_op("casmi::attn_bias_bwd", mutates_args={})
def _attn_bias_bwd(
    grad_bias: torch.Tensor,
    pair_code: torch.Tensor,
    n_rows: int,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    R, H, L, _ = grad_bias.shape
    LL = L * L
    grad_c = grad_bias.contiguous()
    pair_c = pair_code.contiguous()
    has_extra = extra_code is not None
    extra_c = extra_code.contiguous() if has_extra else pair_c
    if R == 0 or LL == 0 or H == 0:
        return torch.zeros((n_rows, H), device=grad_bias.device, dtype=torch.float32)
    partial = torch.empty((R, H, 32), device=grad_bias.device, dtype=torch.float32)
    grid = (R, H)
    wrap_triton(_attn_bias_bwd_kernel)[grid](
        grad_c, pair_c, extra_c, partial,
        LL, H,
        N_SPD=N_SPD_CODES,
        N_BOND=N_BOND_CODES,
        MASKED=SPD_MASKED,
        HAS_EXTRA=has_extra,
        BLOCK_P=256,
    )
    return partial.sum(dim=0).transpose(0, 1)[:n_rows].contiguous()


@_attn_bias_bwd.register_fake
def _attn_bias_bwd_fake(
    grad_bias: torch.Tensor,
    pair_code: torch.Tensor,
    n_rows: int,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    return grad_bias.new_empty((n_rows, grad_bias.shape[1]), dtype=torch.float32)


@_attn_bias_bwd.register_kernel("cpu")
def _attn_bias_bwd_cpu(
    grad_bias: torch.Tensor,
    pair_code: torch.Tensor,
    n_rows: int,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    H = grad_bias.shape[1]
    pc = pair_code.long()
    spd, bond = pc // N_BOND_CODES, pc % N_BOND_CODES
    valid = (spd != SPD_MASKED).reshape(-1)
    g = grad_bias.permute(0, 2, 3, 1).reshape(-1, H).float()
    g = g[valid]
    out = torch.zeros((n_rows, H), device=grad_bias.device, dtype=torch.float32)
    out.index_add_(0, spd.reshape(-1)[valid], g)
    out.index_add_(0, (N_SPD_CODES + bond.reshape(-1))[valid], g)
    if extra_code is not None:
        out.index_add_(0, (N_SPD_CODES + N_BOND_CODES + extra_code.long().reshape(-1))[valid], g)
    return out


def _attn_bias_setup_context(ctx, inputs, output):
    pair_code, table, extra_code = inputs
    ctx.save_for_backward(pair_code, extra_code)
    ctx.n_rows = table.shape[0]
    ctx.table_dtype = table.dtype


def _attn_bias_backward(ctx, grad_out):
    pair_code, extra_code = ctx.saved_tensors
    grad_table = _attn_bias_bwd(grad_out, pair_code, ctx.n_rows, extra_code).to(ctx.table_dtype)
    return None, grad_table, None


_attn_bias_fwd.register_autograd(_attn_bias_backward, setup_context=_attn_bias_setup_context)


def fused_attention_bias(
    pair_code: torch.Tensor,
    table: torch.Tensor,
    extra_code: torch.Tensor | None = None,
) -> torch.Tensor:
    return _attn_bias_fwd(pair_code, table, extra_code)
