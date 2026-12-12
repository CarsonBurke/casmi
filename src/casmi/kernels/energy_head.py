"""Fused, deterministic, atomic-free Triton autograd kernels for Forward-v5/v6/v7 EnergyHead.

Eliminates `selective_ckpt` HBM/recompute overhead and intermediate `(P, D)` materializations
while remaining 100% `torch.compile(fullgraph=True)`-safe and CUDA-graph-safe:

1. `fused_film_gelu_multi_k`: fused presorted FiLM + exact-erf GELU across all `K` energies.
   Reads `h_in` `(P, D)` once across `K`, keeps `scale/beta` per spectrum in registers,
   and computes `(d_h_in, d_eff_scale, d_eff_beta)` in one backward pass with deterministic
   split-spectrum partial reductions (zero float atomics, zero `(P, 2*D)` materialization).
2. `fused_ln_gelu_out_cap`: fused LayerNorm + exact-erf GELU + `item_out` + `LOGIT_CAP * tanh`.
   Saves only `(y, mean, rstd, capped)` (zero `(N, D)` intermediates); backward recomputes
   `xhat -> pre -> hk, gelu'(pre)` in registers from `y` (already read for LN backward) and
   accumulates `(d_ln_w, d_ln_b, d_out_w, d_out_b)` via fixed-grid deterministic partial buffers.
3. `fused_segment_lse_nd`: 2-pass skew-proof blocked segmented online-LSE over presorted `idx`
   for 2D `(M, C)` or 3D `(K, M, C)` finite FP32 inputs. Replaces `segment_amax + exp +
   segment_sum + log` with a single read of `src` in forward and a single pointwise kernel in
   backward (eliminating saved `exp_v`).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

_INV_SQRT2 = 0.7071067811865476
_INV_SQRT2PI = 0.3989422804014327
_SPLIT_M = 4
_LSE_BLOCK = 64
_BWD_GRID_MAX = 256


# ---------------------------------------------------------------------------
# 1. Fused Multi-K FiLM + GELU (presorted pair_spec)
# ---------------------------------------------------------------------------


@triton.jit
def _film_gelu_mk_fwd_kernel(
    h_ptr,
    sc_ptr,
    bi_ptr,
    off_ptr,
    out_ptr,
    P,
    stride_h,
    stride_sc_s,
    stride_sc_k,
    stride_bi_s,
    stride_bi_k,
    stride_out_k,
    stride_out_p,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    s = tl.program_id(0)
    m = tl.program_id(1)
    lo = tl.load(off_ptr + s).to(tl.int32)
    hi = tl.load(off_ptr + s + 1).to(tl.int32)
    n = hi - lo
    if n <= 0:
        return
    chunk = (n + SPLIT_M - 1) // SPLIT_M
    p_start = lo + m * chunk
    p_end = tl.minimum(p_start + chunk, hi)
    if p_start >= p_end:
        return

    d = tl.arange(0, D)
    s64 = s.to(tl.int64)
    sc0 = tl.load(sc_ptr + s64 * stride_sc_s + d).to(tl.float32)
    bi0 = tl.load(bi_ptr + s64 * stride_bi_s + d).to(tl.float32)
    if K >= 2:
        sc1 = tl.load(sc_ptr + s64 * stride_sc_s + stride_sc_k + d).to(tl.float32)
        bi1 = tl.load(bi_ptr + s64 * stride_bi_s + stride_bi_k + d).to(tl.float32)
    if K >= 3:
        sc2 = tl.load(sc_ptr + s64 * stride_sc_s + 2 * stride_sc_k + d).to(tl.float32)
        bi2 = tl.load(bi_ptr + s64 * stride_bi_s + 2 * stride_bi_k + d).to(tl.float32)
    if K >= 4:
        sc3 = tl.load(sc_ptr + s64 * stride_sc_s + 3 * stride_sc_k + d).to(tl.float32)
        bi3 = tl.load(bi_ptr + s64 * stride_bi_s + 3 * stride_bi_k + d).to(tl.float32)

    r_off = tl.arange(0, BLOCK_R)
    for p0 in range(p_start, p_end, BLOCK_R):
        p = p0 + r_off
        mask_p = (p < p_end) & (p < P)
        p64 = p.to(tl.int64)
        h = tl.load(h_ptr + p64[:, None] * stride_h + d[None, :], mask=mask_p[:, None], other=0.0).to(tl.float32)

        x0 = h * sc0[None, :] + bi0[None, :]
        u0 = 0.5 * x0 * (1.0 + tl.erf(x0 * 0.7071067811865476))
        tl.store(
            out_ptr + p64[:, None] * stride_out_p + d[None, :],
            u0.to(out_ptr.dtype.element_ty),
            mask=mask_p[:, None],
        )
        if K >= 2:
            x1 = h * sc1[None, :] + bi1[None, :]
            u1 = 0.5 * x1 * (1.0 + tl.erf(x1 * 0.7071067811865476))
            tl.store(
                out_ptr + stride_out_k + p64[:, None] * stride_out_p + d[None, :],
                u1.to(out_ptr.dtype.element_ty),
                mask=mask_p[:, None],
            )
        if K >= 3:
            x2 = h * sc2[None, :] + bi2[None, :]
            u2 = 0.5 * x2 * (1.0 + tl.erf(x2 * 0.7071067811865476))
            tl.store(
                out_ptr + 2 * stride_out_k + p64[:, None] * stride_out_p + d[None, :],
                u2.to(out_ptr.dtype.element_ty),
                mask=mask_p[:, None],
            )
        if K >= 4:
            x3 = h * sc3[None, :] + bi3[None, :]
            u3 = 0.5 * x3 * (1.0 + tl.erf(x3 * 0.7071067811865476))
            tl.store(
                out_ptr + 3 * stride_out_k + p64[:, None] * stride_out_p + d[None, :],
                u3.to(out_ptr.dtype.element_ty),
                mask=mask_p[:, None],
            )


@triton.jit
def _film_gelu_mk_bwd_kernel(
    du_ptr,
    h_ptr,
    sc_ptr,
    bi_ptr,
    off_ptr,
    dh_ptr,
    psc_ptr,
    pbi_ptr,
    P,
    stride_du_k,
    stride_du_p,
    stride_h,
    stride_sc_s,
    stride_sc_k,
    stride_bi_s,
    stride_bi_k,
    stride_dh,
    stride_p_s,
    stride_p_m,
    stride_p_k,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_M: tl.constexpr,
):
    s = tl.program_id(0)
    m = tl.program_id(1)
    s64 = s.to(tl.int64)
    m64 = m.to(tl.int64)
    d = tl.arange(0, D)

    lo = tl.load(off_ptr + s).to(tl.int32)
    hi = tl.load(off_ptr + s + 1).to(tl.int32)
    n = hi - lo
    base_p = s64 * stride_p_s + m64 * stride_p_m

    if n <= 0:
        z = tl.zeros((D,), dtype=tl.float32)
        tl.store(psc_ptr + base_p + d, z)
        tl.store(pbi_ptr + base_p + d, z)
        if K >= 2:
            tl.store(psc_ptr + base_p + stride_p_k + d, z)
            tl.store(pbi_ptr + base_p + stride_p_k + d, z)
        if K >= 3:
            tl.store(psc_ptr + base_p + 2 * stride_p_k + d, z)
            tl.store(pbi_ptr + base_p + 2 * stride_p_k + d, z)
        if K >= 4:
            tl.store(psc_ptr + base_p + 3 * stride_p_k + d, z)
            tl.store(pbi_ptr + base_p + 3 * stride_p_k + d, z)
        return

    chunk = (n + SPLIT_M - 1) // SPLIT_M
    p_start = lo + m * chunk
    p_end = tl.minimum(p_start + chunk, hi)
    if p_start >= p_end:
        z = tl.zeros((D,), dtype=tl.float32)
        tl.store(psc_ptr + base_p + d, z)
        tl.store(pbi_ptr + base_p + d, z)
        if K >= 2:
            tl.store(psc_ptr + base_p + stride_p_k + d, z)
            tl.store(pbi_ptr + base_p + stride_p_k + d, z)
        if K >= 3:
            tl.store(psc_ptr + base_p + 2 * stride_p_k + d, z)
            tl.store(pbi_ptr + base_p + 2 * stride_p_k + d, z)
        if K >= 4:
            tl.store(psc_ptr + base_p + 3 * stride_p_k + d, z)
            tl.store(pbi_ptr + base_p + 3 * stride_p_k + d, z)
        return

    sc0 = tl.load(sc_ptr + s64 * stride_sc_s + d).to(tl.float32)
    bi0 = tl.load(bi_ptr + s64 * stride_bi_s + d).to(tl.float32)
    acc_ds0 = tl.zeros((D,), dtype=tl.float32)
    acc_db0 = tl.zeros((D,), dtype=tl.float32)
    if K >= 2:
        sc1 = tl.load(sc_ptr + s64 * stride_sc_s + stride_sc_k + d).to(tl.float32)
        bi1 = tl.load(bi_ptr + s64 * stride_bi_s + stride_bi_k + d).to(tl.float32)
        acc_ds1 = tl.zeros((D,), dtype=tl.float32)
        acc_db1 = tl.zeros((D,), dtype=tl.float32)
    if K >= 3:
        sc2 = tl.load(sc_ptr + s64 * stride_sc_s + 2 * stride_sc_k + d).to(tl.float32)
        bi2 = tl.load(bi_ptr + s64 * stride_bi_s + 2 * stride_bi_k + d).to(tl.float32)
        acc_ds2 = tl.zeros((D,), dtype=tl.float32)
        acc_db2 = tl.zeros((D,), dtype=tl.float32)
    if K >= 4:
        sc3 = tl.load(sc_ptr + s64 * stride_sc_s + 3 * stride_sc_k + d).to(tl.float32)
        bi3 = tl.load(bi_ptr + s64 * stride_bi_s + 3 * stride_bi_k + d).to(tl.float32)
        acc_ds3 = tl.zeros((D,), dtype=tl.float32)
        acc_db3 = tl.zeros((D,), dtype=tl.float32)

    r_off = tl.arange(0, BLOCK_R)
    for p0 in range(p_start, p_end, BLOCK_R):
        p = p0 + r_off
        mask_p = (p < p_end) & (p < P)
        p64 = p.to(tl.int64)
        h = tl.load(h_ptr + p64[:, None] * stride_h + d[None, :], mask=mask_p[:, None], other=0.0).to(tl.float32)

        du0 = tl.load(du_ptr + p64[:, None] * stride_du_p + d[None, :], mask=mask_p[:, None], other=0.0).to(tl.float32)
        x0 = h * sc0[None, :] + bi0[None, :]
        cdf0 = 0.5 * (1.0 + tl.erf(x0 * 0.7071067811865476))
        pdf0 = 0.3989422804014327 * tl.exp(-0.5 * x0 * x0)
        dm0 = tl.where(mask_p[:, None], du0 * (cdf0 + x0 * pdf0), 0.0)
        dh = dm0 * sc0[None, :]
        acc_ds0 += tl.sum(dm0 * h, axis=0)
        acc_db0 += tl.sum(dm0, axis=0)

        if K >= 2:
            du1 = tl.load(
                du_ptr + stride_du_k + p64[:, None] * stride_du_p + d[None, :],
                mask=mask_p[:, None],
                other=0.0,
            ).to(tl.float32)
            x1 = h * sc1[None, :] + bi1[None, :]
            cdf1 = 0.5 * (1.0 + tl.erf(x1 * 0.7071067811865476))
            pdf1 = 0.3989422804014327 * tl.exp(-0.5 * x1 * x1)
            dm1 = tl.where(mask_p[:, None], du1 * (cdf1 + x1 * pdf1), 0.0)
            dh += dm1 * sc1[None, :]
            acc_ds1 += tl.sum(dm1 * h, axis=0)
            acc_db1 += tl.sum(dm1, axis=0)

        if K >= 3:
            du2 = tl.load(
                du_ptr + 2 * stride_du_k + p64[:, None] * stride_du_p + d[None, :],
                mask=mask_p[:, None],
                other=0.0,
            ).to(tl.float32)
            x2 = h * sc2[None, :] + bi2[None, :]
            cdf2 = 0.5 * (1.0 + tl.erf(x2 * 0.7071067811865476))
            pdf2 = 0.3989422804014327 * tl.exp(-0.5 * x2 * x2)
            dm2 = tl.where(mask_p[:, None], du2 * (cdf2 + x2 * pdf2), 0.0)
            dh += dm2 * sc2[None, :]
            acc_ds2 += tl.sum(dm2 * h, axis=0)
            acc_db2 += tl.sum(dm2, axis=0)

        if K >= 4:
            du3 = tl.load(
                du_ptr + 3 * stride_du_k + p64[:, None] * stride_du_p + d[None, :],
                mask=mask_p[:, None],
                other=0.0,
            ).to(tl.float32)
            x3 = h * sc3[None, :] + bi3[None, :]
            cdf3 = 0.5 * (1.0 + tl.erf(x3 * 0.7071067811865476))
            pdf3 = 0.3989422804014327 * tl.exp(-0.5 * x3 * x3)
            dm3 = tl.where(mask_p[:, None], du3 * (cdf3 + x3 * pdf3), 0.0)
            dh += dm3 * sc3[None, :]
            acc_ds3 += tl.sum(dm3 * h, axis=0)
            acc_db3 += tl.sum(dm3, axis=0)

        tl.store(
            dh_ptr + p64[:, None] * stride_dh + d[None, :],
            dh.to(dh_ptr.dtype.element_ty),
            mask=mask_p[:, None],
        )

    tl.store(psc_ptr + base_p + d, acc_ds0)
    tl.store(pbi_ptr + base_p + d, acc_db0)
    if K >= 2:
        tl.store(psc_ptr + base_p + stride_p_k + d, acc_ds1)
        tl.store(pbi_ptr + base_p + stride_p_k + d, acc_db1)
    if K >= 3:
        tl.store(psc_ptr + base_p + 2 * stride_p_k + d, acc_ds2)
        tl.store(pbi_ptr + base_p + 2 * stride_p_k + d, acc_db2)
    if K >= 4:
        tl.store(psc_ptr + base_p + 3 * stride_p_k + d, acc_ds3)
        tl.store(pbi_ptr + base_p + 3 * stride_p_k + d, acc_db3)


@triton_op("casmi::film_gelu_mk_fwd", mutates_args={})
def _film_gelu_mk_fwd_op(
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    if not h_in.is_cuda:
        return _film_gelu_mk_fwd_cpu(h_in, eff_scale, eff_beta, offsets)
    P, D = h_in.shape
    S, K, _ = eff_scale.shape
    out = torch.empty((K, P, D), device=h_in.device, dtype=h_in.dtype)
    if P == 0 or S == 0 or K == 0:
        return out
    h_c = h_in.contiguous()
    sc_c = eff_scale.contiguous()
    bi_c = eff_beta.contiguous()
    off_c = offsets.contiguous()
    block_r = 32 if D <= 256 else 16
    wrap_triton(_film_gelu_mk_fwd_kernel)[(S, _SPLIT_M)](
        h_c,
        sc_c,
        bi_c,
        off_c,
        out,
        P,
        h_c.stride(0),
        sc_c.stride(0),
        sc_c.stride(1),
        bi_c.stride(0),
        bi_c.stride(1),
        out.stride(0),
        out.stride(1),
        K=K,
        D=D,
        BLOCK_R=block_r,
        SPLIT_M=_SPLIT_M,
        num_warps=4,
        num_stages=2,
    )
    return out


@_film_gelu_mk_fwd_op.register_fake
def _film_gelu_mk_fwd_fake(
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    return h_in.new_empty((eff_scale.shape[1], h_in.shape[0], h_in.shape[1]))


@_film_gelu_mk_fwd_op.register_kernel("cpu")
def _film_gelu_mk_fwd_cpu(
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    P, D = h_in.shape
    S, K, _ = eff_scale.shape
    if P == 0 or S == 0 or K == 0:
        return h_in.new_empty((K, P, D))
    counts = (offsets[1:] - offsets[:-1]).clamp(min=0)
    pair_spec = torch.repeat_interleave(torch.arange(S, device=h_in.device, dtype=torch.long), counts)
    sc = eff_scale.float().index_select(0, pair_spec).permute(1, 0, 2)
    bi = eff_beta.float().index_select(0, pair_spec).permute(1, 0, 2)
    x = h_in.float().unsqueeze(0) * sc + bi
    return F.gelu(x).to(h_in.dtype)


@triton_op("casmi::film_gelu_mk_bwd", mutates_args={})
def _film_gelu_mk_bwd_op(
    grad_u: torch.Tensor,
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not h_in.is_cuda:
        return _film_gelu_mk_bwd_cpu(grad_u, h_in, eff_scale, eff_beta, offsets)
    P, D = h_in.shape
    S, K, _ = eff_scale.shape
    dh = torch.zeros((P, D), device=h_in.device, dtype=h_in.dtype)
    if P == 0 or S == 0 or K == 0:
        return (
            dh,
            torch.zeros_like(eff_scale),
            torch.zeros_like(eff_beta),
        )
    du_c = grad_u.contiguous()
    h_c = h_in.contiguous()
    sc_c = eff_scale.contiguous()
    bi_c = eff_beta.contiguous()
    off_c = offsets.contiguous()
    part_sc = torch.empty((S, _SPLIT_M, K, D), device=h_in.device, dtype=torch.float32)
    part_bi = torch.empty((S, _SPLIT_M, K, D), device=h_in.device, dtype=torch.float32)
    block_r = 32 if D <= 256 else 16
    wrap_triton(_film_gelu_mk_bwd_kernel)[(S, _SPLIT_M)](
        du_c,
        h_c,
        sc_c,
        bi_c,
        off_c,
        dh,
        part_sc,
        part_bi,
        P,
        du_c.stride(0),
        du_c.stride(1),
        h_c.stride(0),
        sc_c.stride(0),
        sc_c.stride(1),
        bi_c.stride(0),
        bi_c.stride(1),
        dh.stride(0),
        part_sc.stride(0),
        part_sc.stride(1),
        part_sc.stride(2),
        K=K,
        D=D,
        BLOCK_R=block_r,
        SPLIT_M=_SPLIT_M,
        num_warps=4,
        num_stages=2,
    )
    d_sc = part_sc.sum(dim=1).to(eff_scale.dtype)
    d_bi = part_bi.sum(dim=1).to(eff_beta.dtype)
    return dh, d_sc, d_bi


@_film_gelu_mk_bwd_op.register_fake
def _film_gelu_mk_bwd_fake(
    grad_u: torch.Tensor,
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(h_in),
        torch.empty_like(eff_scale),
        torch.empty_like(eff_beta),
    )


@_film_gelu_mk_bwd_op.register_kernel("cpu")
def _film_gelu_mk_bwd_cpu(
    grad_u: torch.Tensor,
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    P, D = h_in.shape
    S, K, _ = eff_scale.shape
    if P == 0 or S == 0 or K == 0:
        return torch.zeros_like(h_in), torch.zeros_like(eff_scale), torch.zeros_like(eff_beta)
    counts = (offsets[1:] - offsets[:-1]).clamp(min=0)
    pair_spec = torch.repeat_interleave(torch.arange(S, device=h_in.device, dtype=torch.long), counts)
    h_f = h_in.float()
    sc = eff_scale.float().index_select(0, pair_spec).permute(1, 0, 2)
    bi = eff_beta.float().index_select(0, pair_spec).permute(1, 0, 2)
    x = h_f.unsqueeze(0) * sc + bi
    cdf = 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))
    pdf = _INV_SQRT2PI * torch.exp(-0.5 * x * x)
    dm = grad_u.float() * (cdf + x * pdf)
    dh = (dm * sc).sum(dim=0).to(h_in.dtype)
    d_sc = torch.zeros((S, K, D), dtype=torch.float32)
    d_bi = torch.zeros((S, K, D), dtype=torch.float32)
    d_sc.index_add_(0, pair_spec, (dm * h_f.unsqueeze(0)).permute(1, 0, 2))
    d_bi.index_add_(0, pair_spec, dm.permute(1, 0, 2))
    return dh, d_sc.to(eff_scale.dtype), d_bi.to(eff_beta.dtype)


class _FusedFilmGeluMultiK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        eff_scale: torch.Tensor,
        eff_beta: torch.Tensor,
        pair_spec: torch.Tensor,
    ) -> torch.Tensor:
        S = eff_scale.shape[0]
        offsets = torch.searchsorted(
            pair_spec.contiguous(),
            torch.arange(S + 1, device=pair_spec.device, dtype=pair_spec.dtype),
        )
        u = _film_gelu_mk_fwd_op(h_in, eff_scale, eff_beta, offsets)
        ctx.save_for_backward(h_in, eff_scale, eff_beta, offsets)
        return u

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor):
        h_in, eff_scale, eff_beta, offsets = ctx.saved_tensors
        dh, d_sc, d_bi = _film_gelu_mk_bwd_op(grad_u, h_in, eff_scale, eff_beta, offsets)
        return dh, d_sc, d_bi, None


def fused_film_gelu_multi_k(
    h_in: torch.Tensor,
    eff_scale: torch.Tensor,
    eff_beta: torch.Tensor,
    pair_spec: torch.Tensor,
    *,
    presorted: bool = True,
) -> torch.Tensor:
    """Fused presorted FiLM + exact-erf GELU: `(P, D), (S, K, D), (S, K, D), (P,) -> (K, P, D)`."""
    K = int(eff_scale.shape[1])
    D = int(h_in.shape[1])
    if presorted and h_in.is_cuda and D in (64, 128, 256, 512) and K in (1, 2, 3, 4):
        return _FusedFilmGeluMultiK.apply(h_in, eff_scale, eff_beta, pair_spec)
    # Reference / CPU / K > 3 fallback
    act = h_in.dtype
    ps = pair_spec.long()
    sc = eff_scale.index_select(0, ps).permute(1, 0, 2).to(act)
    bi = eff_beta.index_select(0, ps).permute(1, 0, 2).to(act)
    return F.gelu(h_in.unsqueeze(0) * sc + bi)


# ---------------------------------------------------------------------------
# 2. Fused LayerNorm + GELU + item_out Linear + LOGIT_CAP * tanh
# ---------------------------------------------------------------------------


@triton.jit
def _ln_gelu_out_cap_fwd_kernel(
    y_ptr,
    ln_w_ptr,
    ln_b_ptr,
    ow_ptr,
    ob_ptr,
    out_ptr,
    mean_ptr,
    rstd_ptr,
    N,
    stride_y,
    stride_ow,
    stride_out,
    eps: tl.constexpr,
    logit_cap: tl.constexpr,
    D: tl.constexpr,
    ITEMS_C: tl.constexpr,
    BI: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_BF16_OUT: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    mask_r = r < N
    r64 = r.to(tl.int64)
    d = tl.arange(0, D)
    j = tl.arange(0, BI)
    mask_j = j < ITEMS_C

    eps_f = tl.full((), eps, tl.float32)
    cap_f = tl.full((), logit_cap, tl.float32)
    inv_cap_f = tl.full((), 1.0 / logit_cap, tl.float32)

    y = tl.load(y_ptr + r64[:, None] * stride_y + d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(y, axis=1) / D
    diff = y - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / D
    rstd = tl.rsqrt(var + eps_f)

    tl.store(mean_ptr + r64, mean, mask=mask_r)
    tl.store(rstd_ptr + r64, rstd, mask=mask_r)

    ln_w = tl.load(ln_w_ptr + d).to(tl.float32)
    ln_b = tl.load(ln_b_ptr + d).to(tl.float32)
    pre = diff * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
    hk = (0.5 * pre * (1.0 + tl.erf(pre * 0.7071067811865476))).to(tl.float32)

    # ow is (ITEMS_C, D); load transposed (D, BI)
    w_t = tl.load(ow_ptr + j[None, :] * stride_ow + d[:, None], mask=mask_j[None, :], other=0.0)
    b_o = tl.load(ob_ptr + j, mask=mask_j, other=0.0).to(tl.float32)
    if USE_BF16_OUT:
        raw = tl.dot(hk.to(tl.bfloat16), w_t.to(tl.bfloat16)) + b_o[None, :]
    else:
        raw = tl.dot(hk, w_t.to(tl.float32), input_precision="ieee") + b_o[None, :]

    z = raw * inv_cap_f
    az = tl.abs(z)
    e = tl.exp(-2.0 * az)
    th = (1.0 - e) / (1.0 + e)
    capped = cap_f * tl.where(z >= 0.0, th, -th)
    tl.store(
        out_ptr + r64[:, None] * stride_out + j[None, :],
        capped,
        mask=mask_r[:, None] & mask_j[None, :],
    )


@triton.jit
def _ln_gelu_out_cap_bwd_kernel(
    dcap_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    cap_ptr,
    ln_w_ptr,
    ln_b_ptr,
    ow_ptr,
    dy_ptr,
    plnw_ptr,
    plnb_ptr,
    pow_ptr,
    pob_ptr,
    N,
    G,
    stride_dcap,
    stride_y,
    stride_cap,
    stride_ow,
    stride_dy,
    logit_cap: tl.constexpr,
    D: tl.constexpr,
    ITEMS_C: tl.constexpr,
    BI: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_BF16_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    pid64 = pid.to(tl.int64)
    d = tl.arange(0, D)
    j = tl.arange(0, BI)
    mask_j = j < ITEMS_C

    ln_w = tl.load(ln_w_ptr + d).to(tl.float32)
    ln_b = tl.load(ln_b_ptr + d).to(tl.float32)
    ow = tl.load(ow_ptr + j[:, None] * stride_ow + d[None, :], mask=mask_j[:, None], other=0.0)
    if USE_BF16_OUT:
        ow_dot = ow.to(tl.bfloat16)
    else:
        ow_dot = ow.to(tl.float32)

    acc_ln_w = tl.zeros((D,), dtype=tl.float32)
    acc_ln_b = tl.zeros((D,), dtype=tl.float32)
    acc_ob = tl.zeros((BI,), dtype=tl.float32)
    acc_ow = tl.zeros((BI, D), dtype=tl.float32)

    r_off = tl.arange(0, BLOCK_R)
    step = G * BLOCK_R
    inv_cap = tl.full((), 1.0 / logit_cap, tl.float32)

    for r0 in range(pid * BLOCK_R, N, step):
        r = r0 + r_off
        mask_r = r < N
        r64 = r.to(tl.int64)

        y = tl.load(y_ptr + r64[:, None] * stride_y + d[None, :], mask=mask_r[:, None], other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + r64, mask=mask_r, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + r64, mask=mask_r, other=0.0).to(tl.float32)

        cap = tl.load(
            cap_ptr + r64[:, None] * stride_cap + j[None, :],
            mask=mask_r[:, None] & mask_j[None, :],
            other=0.0,
        ).to(tl.float32)
        dcap = tl.load(
            dcap_ptr + r64[:, None] * stride_dcap + j[None, :],
            mask=mask_r[:, None] & mask_j[None, :],
            other=0.0,
        ).to(tl.float32)

        t = cap * inv_cap
        d_raw = tl.where(mask_r[:, None] & mask_j[None, :], dcap * (1.0 - t * t), 0.0).to(tl.float32)
        acc_ob += tl.sum(d_raw, axis=0)

        xhat = (y - mean[:, None]) * rstd[:, None]
        pre = xhat * ln_w[None, :] + ln_b[None, :]
        cdf = 0.5 * (1.0 + tl.erf(pre * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * pre * pre)
        hk = tl.where(mask_r[:, None], pre * cdf, 0.0).to(tl.float32)
        gelu_p = (cdf + pre * pdf).to(tl.float32)

        if USE_BF16_OUT:
            d_raw_b = d_raw.to(tl.bfloat16)
            acc_ow = tl.dot(tl.trans(d_raw_b), hk.to(tl.bfloat16), acc_ow)
            d_hk = tl.dot(d_raw_b, ow_dot)
        else:
            acc_ow = tl.dot(tl.trans(d_raw), hk, acc_ow, input_precision="ieee")
            d_hk = tl.dot(d_raw, ow_dot, input_precision="ieee")

        d_pre = tl.where(mask_r[:, None], d_hk * gelu_p, 0.0)
        acc_ln_w += tl.sum(d_pre * xhat, axis=0)
        acc_ln_b += tl.sum(d_pre, axis=0)

        dxhat = d_pre * ln_w[None, :]
        c1 = tl.sum(dxhat, axis=1) / D
        c2 = tl.sum(dxhat * xhat, axis=1) / D
        d_y = rstd[:, None] * (dxhat - c1[:, None] - xhat * c2[:, None])
        tl.store(
            dy_ptr + r64[:, None] * stride_dy + d[None, :],
            d_y.to(dy_ptr.dtype.element_ty),
            mask=mask_r[:, None],
        )

    tl.store(plnw_ptr + pid64 * D + d, acc_ln_w)
    tl.store(plnb_ptr + pid64 * D + d, acc_ln_b)
    tl.store(pob_ptr + pid64 * ITEMS_C + j, acc_ob, mask=mask_j)
    tl.store(pow_ptr + pid64 * (ITEMS_C * D) + j[:, None] * D + d[None, :], acc_ow, mask=mask_j[:, None])


@triton_op("casmi::ln_gelu_out_cap_fwd", mutates_args={})
def _ln_gelu_out_cap_fwd_op(
    y: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
    eps: float,
    logit_cap: float,
    use_bf16_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not y.is_cuda:
        return _ln_gelu_out_cap_fwd_cpu(y, ln_w, ln_b, out_w, out_b, eps, logit_cap, use_bf16_out)
    N, D = y.shape
    items = out_w.shape[0]
    out = torch.empty((N, items), device=y.device, dtype=torch.float32)
    mean = torch.empty((N,), device=y.device, dtype=torch.float32)
    rstd = torch.empty((N,), device=y.device, dtype=torch.float32)
    if N == 0:
        return out, mean, rstd
    y_c = y.contiguous()
    ln_w_c = ln_w.contiguous()
    ln_b_c = ln_b.contiguous()
    ow_c = out_w.contiguous()
    ob_c = out_b.contiguous()
    bi = max(16, triton.next_power_of_2(items))
    block_r = 32 if (D <= 256 and use_bf16_out) else 16
    grid = (triton.cdiv(N, block_r),)
    wrap_triton(_ln_gelu_out_cap_fwd_kernel)[grid](
        y_c,
        ln_w_c,
        ln_b_c,
        ow_c,
        ob_c,
        out,
        mean,
        rstd,
        N,
        y_c.stride(0),
        ow_c.stride(0),
        out.stride(0),
        eps,
        logit_cap,
        D=D,
        ITEMS_C=items,
        BI=bi,
        BLOCK_R=block_r,
        USE_BF16_OUT=use_bf16_out,
        num_warps=4,
        num_stages=2,
    )
    return out, mean, rstd


@_ln_gelu_out_cap_fwd_op.register_fake
def _ln_gelu_out_cap_fwd_fake(
    y: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
    eps: float,
    logit_cap: float,
    use_bf16_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = y.shape[0]
    items = out_w.shape[0]
    return (
        y.new_empty((N, items), dtype=torch.float32),
        y.new_empty((N,), dtype=torch.float32),
        y.new_empty((N,), dtype=torch.float32),
    )


@_ln_gelu_out_cap_fwd_op.register_kernel("cpu")
def _ln_gelu_out_cap_fwd_cpu(
    y: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
    eps: float,
    logit_cap: float,
    use_bf16_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y_f = y.float()
    mean = y_f.mean(dim=-1)
    diff = y_f - mean.unsqueeze(-1)
    var = (diff * diff).mean(dim=-1)
    rstd = torch.rsqrt(var + eps)
    pre = diff * rstd.unsqueeze(-1) * ln_w.float() + ln_b.float()
    hk = F.gelu(pre)
    if use_bf16_out:
        raw = F.linear(hk.to(torch.bfloat16), out_w.to(torch.bfloat16), out_b.to(torch.bfloat16)).float()
    else:
        raw = F.linear(hk, out_w.float(), out_b.float())
    out = logit_cap * torch.tanh(raw / logit_cap)
    return out, mean, rstd


@triton_op("casmi::ln_gelu_out_cap_bwd", mutates_args={})
def _ln_gelu_out_cap_bwd_op(
    grad_cap: torch.Tensor,
    y: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    cap: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    logit_cap: float,
    use_bf16_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not y.is_cuda:
        return _ln_gelu_out_cap_bwd_cpu(grad_cap, y, mean, rstd, cap, ln_w, ln_b, out_w, logit_cap, use_bf16_out)
    N, D = y.shape
    items = out_w.shape[0]
    d_y = torch.empty_like(y)
    if N == 0:
        return (
            d_y,
            torch.zeros_like(ln_w),
            torch.zeros_like(ln_b),
            torch.zeros_like(out_w),
            torch.zeros((items,), device=y.device, dtype=out_w.dtype),
        )
    dcap_c = grad_cap.contiguous()
    y_c = y.contiguous()
    cap_c = cap.contiguous()
    ln_w_c = ln_w.contiguous()
    ln_b_c = ln_b.contiguous()
    ow_c = out_w.contiguous()
    bi = max(16, triton.next_power_of_2(items))
    block_r = 32 if (D <= 256 and use_bf16_out) else 16
    G = min(_BWD_GRID_MAX, triton.cdiv(N, block_r))
    part_lnw = torch.empty((G, D), device=y.device, dtype=torch.float32)
    part_lnb = torch.empty((G, D), device=y.device, dtype=torch.float32)
    part_ow = torch.empty((G, items, D), device=y.device, dtype=torch.float32)
    part_ob = torch.empty((G, items), device=y.device, dtype=torch.float32)
    wrap_triton(_ln_gelu_out_cap_bwd_kernel)[(G,)](
        dcap_c,
        y_c,
        mean.contiguous(),
        rstd.contiguous(),
        cap_c,
        ln_w_c,
        ln_b_c,
        ow_c,
        d_y,
        part_lnw,
        part_lnb,
        part_ow,
        part_ob,
        N,
        G,
        dcap_c.stride(0),
        y_c.stride(0),
        cap_c.stride(0),
        ow_c.stride(0),
        d_y.stride(0),
        logit_cap,
        D=D,
        ITEMS_C=items,
        BI=bi,
        BLOCK_R=block_r,
        USE_BF16_OUT=use_bf16_out,
        num_warps=8,
        num_stages=2,
    )
    return (
        d_y,
        part_lnw.sum(dim=0).to(ln_w.dtype),
        part_lnb.sum(dim=0).to(ln_b.dtype),
        part_ow.sum(dim=0).to(out_w.dtype),
        part_ob.sum(dim=0).to(out_w.dtype),
    )


@_ln_gelu_out_cap_bwd_op.register_fake
def _ln_gelu_out_cap_bwd_fake(
    grad_cap: torch.Tensor,
    y: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    cap: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    logit_cap: float,
    use_bf16_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(y),
        torch.empty_like(ln_w),
        torch.empty_like(ln_b),
        torch.empty_like(out_w),
        out_w.new_empty((out_w.shape[0],)),
    )


@_ln_gelu_out_cap_bwd_op.register_kernel("cpu")
def _ln_gelu_out_cap_bwd_cpu(
    grad_cap: torch.Tensor,
    y: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    cap: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    logit_cap: float,
    use_bf16_out: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = y.shape
    if N == 0:
        return (
            torch.empty_like(y),
            torch.zeros_like(ln_w),
            torch.zeros_like(ln_b),
            torch.zeros_like(out_w),
            torch.zeros((out_w.shape[0],), dtype=out_w.dtype),
        )
    t = cap.float() / logit_cap
    d_raw = grad_cap.float() * (1.0 - t * t)
    xhat = (y.float() - mean.unsqueeze(-1)) * rstd.unsqueeze(-1)
    pre = xhat * ln_w.float() + ln_b.float()
    cdf = 0.5 * (1.0 + torch.erf(pre * _INV_SQRT2))
    pdf = _INV_SQRT2PI * torch.exp(-0.5 * pre * pre)
    hk = pre * cdf
    gelu_p = cdf + pre * pdf
    d_ob = d_raw.sum(dim=0)
    if use_bf16_out:
        d_ow = (d_raw.to(torch.bfloat16).t() @ hk.to(torch.bfloat16)).float()
        d_hk = (d_raw.to(torch.bfloat16) @ out_w.to(torch.bfloat16)).float()
    else:
        d_ow = d_raw.t() @ hk
        d_hk = d_raw @ out_w.float()
    d_pre = d_hk * gelu_p
    d_ln_w = (d_pre * xhat).sum(dim=0)
    d_ln_b = d_pre.sum(dim=0)
    dxhat = d_pre * ln_w.float()
    c1 = dxhat.mean(dim=-1, keepdim=True)
    c2 = (dxhat * xhat).mean(dim=-1, keepdim=True)
    d_y = rstd.unsqueeze(-1) * (dxhat - c1 - xhat * c2)
    return (
        d_y.to(y.dtype),
        d_ln_w.to(ln_w.dtype),
        d_ln_b.to(ln_b.dtype),
        d_ow.to(out_w.dtype),
        d_ob.to(out_w.dtype),
    )


class _FusedLnGeluOutCap(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        y: torch.Tensor,
        ln_w: torch.Tensor,
        ln_b: torch.Tensor,
        out_w: torch.Tensor,
        out_b: torch.Tensor,
        eps: float,
        logit_cap: float,
        use_bf16_out: bool,
    ) -> torch.Tensor:
        out, mean, rstd = _ln_gelu_out_cap_fwd_op(y, ln_w, ln_b, out_w, out_b, eps, logit_cap, use_bf16_out)
        ctx.save_for_backward(y, mean, rstd, out, ln_w, ln_b, out_w)
        ctx.logit_cap = logit_cap
        ctx.use_bf16_out = use_bf16_out
        ctx.out_b_dtype = out_b.dtype
        return out

    @staticmethod
    def backward(ctx, grad_cap: torch.Tensor):
        y, mean, rstd, out, ln_w, ln_b, out_w = ctx.saved_tensors
        d_y, d_lnw, d_lnb, d_ow, d_ob = _ln_gelu_out_cap_bwd_op(
            grad_cap, y, mean, rstd, out, ln_w, ln_b, out_w, ctx.logit_cap, ctx.use_bf16_out
        )
        return d_y, d_lnw, d_lnb, d_ow, d_ob.to(ctx.out_b_dtype), None, None, None


def fused_ln_gelu_out_cap(
    y: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_w: torch.Tensor,
    out_b: torch.Tensor,
    eps: float,
    logit_cap: float,
    *,
    use_bf16_out: bool = False,
) -> torch.Tensor:
    """Fused LayerNorm + GELU + `item_out` + `logit_cap * tanh(raw / logit_cap)`."""
    D = int(y.shape[-1])
    items = int(out_w.shape[0])
    if y.is_cuda and D in (64, 128, 256, 512) and (1 <= items <= 64):
        return _FusedLnGeluOutCap.apply(y, ln_w, ln_b, out_w, out_b, float(eps), float(logit_cap), bool(use_bf16_out))
    # CPU / fallback
    act = y.dtype
    with torch.autocast(y.device.type, enabled=False):
        if act == torch.bfloat16:
            pre = F.layer_norm(y, (D,), ln_w.to(act), ln_b.to(act), eps)
            hk = F.gelu(pre)
            if use_bf16_out:
                raw = F.linear(hk, out_w.to(act), out_b.to(act)).float()
            else:
                raw = F.linear(hk.float(), out_w.float(), out_b.float())
        else:
            pre = F.layer_norm(y, (D,), ln_w, ln_b, eps)
            hk = F.gelu(pre)
            raw = F.linear(hk.float(), out_w.float(), out_b.float())
        return logit_cap * torch.tanh(raw / logit_cap)


# ---------------------------------------------------------------------------
# 3. Fused Presorted Blocked Segmented Online-LSE (2D or 3D, finite FP32)
# ---------------------------------------------------------------------------


@triton.jit
def _segmented_lse_combine(seg_a, m_a, s_a, seg_b, m_b, s_b):
    same = seg_a == seg_b
    m = tl.where(same, tl.maximum(m_a, m_b), m_b)
    s = tl.where(same, s_a * tl.exp(m_a - m) + s_b * tl.exp(m_b - m), s_b)
    return seg_b, m, s


@triton.jit
def _block_lse_fwd_kernel(
    src_ptr,
    keys_ptr,
    off_ptr,
    out_ptr,
    pm_ptr,
    ps_ptr,
    M,
    rows,
    C,
    stride_sk,
    stride_sm,
    stride_ok,
    stride_or,
    stride_pk,
    BLOCK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c_blk = tl.program_id(1)
    k = tl.program_id(2).to(tl.int64)

    cols = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < C
    i = tl.arange(0, BLOCK)
    p = b * BLOCK + i
    pmask = p < M

    seg = tl.minimum(tl.maximum(tl.load(keys_ptr + p, mask=pmask, other=rows), -1), rows).to(tl.int32)
    nxt = tl.minimum(tl.maximum(tl.load(keys_ptr + p + 1, mask=(p + 1) < M, other=rows), -1), rows).to(tl.int32)

    val = tl.load(
        src_ptr + k * stride_sk + p.to(tl.int64)[:, None] * stride_sm + cols[None, :],
        mask=pmask[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    ones = tl.where(pmask[:, None] & cmask[None, :], 1.0, 0.0)

    _, m_acc, s_acc = tl.associative_scan(
        (tl.broadcast_to(seg[:, None], (BLOCK, BLOCK_C)), val, ones),
        0,
        _segmented_lse_combine,
    )

    in_range = pmask & (seg >= 0) & (seg < rows)
    last = in_range & ((seg != nxt) | (i == BLOCK - 1))
    n = tl.where(in_range, seg, 0)
    lo = tl.load(off_ptr + n, mask=in_range, other=0)
    hi = tl.load(off_ptr + n + 1, mask=in_range, other=0)
    first_p = b * BLOCK
    complete = (lo >= first_p) & (hi <= first_p + BLOCK)
    which = tl.where(lo <= first_p, 0, 1)

    m2 = cmask[None, :]
    lse = tl.log(tl.maximum(s_acc, 1e-38)) + m_acc
    tl.store(
        out_ptr + k * stride_ok + n.to(tl.int64)[:, None] * stride_or + cols[None, :],
        lse,
        mask=(last & complete)[:, None] & m2,
    )
    p_idx = k * stride_pk + ((b * 2 + which).to(tl.int64) * C)[:, None] + cols[None, :]
    tl.store(pm_ptr + p_idx, m_acc, mask=(last & ~complete)[:, None] & m2)
    tl.store(ps_ptr + p_idx, s_acc, mask=(last & ~complete)[:, None] & m2)


@triton.jit
def _block_lse_finish_kernel(
    keys_ptr,
    off_ptr,
    out_ptr,
    pm_ptr,
    ps_ptr,
    rows,
    C,
    stride_ok,
    stride_or,
    stride_pk,
    BLOCK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c_blk = tl.program_id(1)
    k = tl.program_id(2).to(tl.int64)

    cols = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < C
    first_p = b * BLOCK
    n = tl.minimum(tl.maximum(tl.load(keys_ptr + first_p), -1), rows).to(tl.int32)
    if (n >= 0) & (n < rows):
        lo = tl.load(off_ptr + n)
        hi = tl.load(off_ptr + n + 1)
        b0 = lo // BLOCK
        b1 = (hi - 1) // BLOCK
        if (b0 < b) & (b1 == b):
            which = tl.where(lo == b0 * BLOCK, 0, 1)
            base_k = k * stride_pk
            m_acc = tl.load(pm_ptr + base_k + (b0 * 2 + which).to(tl.int64) * C + cols, mask=cmask, other=0.0)
            s_acc = tl.load(ps_ptr + base_k + (b0 * 2 + which).to(tl.int64) * C + cols, mask=cmask, other=0.0)
            for bb in range(b0 + 1, b1 + 1):
                slot = base_k + bb * (2 * C) + cols
                m_b = tl.load(pm_ptr + slot, mask=cmask, other=0.0)
                s_b = tl.load(ps_ptr + slot, mask=cmask, other=0.0)
                m_new = tl.maximum(m_acc, m_b)
                s_acc = s_acc * tl.exp(m_acc - m_new) + s_b * tl.exp(m_b - m_new)
                m_acc = m_new
            tl.store(
                out_ptr + k * stride_ok + n.to(tl.int64) * stride_or + cols,
                tl.log(s_acc) + m_acc,
                mask=cmask,
            )


@triton.jit
def _block_lse_bwd_kernel(
    src_ptr,
    out_ptr,
    grad_ptr,
    keys_ptr,
    dsrc_ptr,
    M,
    rows,
    C,
    stride_sk,
    stride_sm,
    stride_ok,
    stride_or,
    stride_gk,
    stride_gr,
    stride_dk,
    stride_dm,
    BLOCK: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c_blk = tl.program_id(1)
    k = tl.program_id(2).to(tl.int64)

    cols = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < C
    p = b * BLOCK + tl.arange(0, BLOCK)
    pmask = p < M
    p64 = p.to(tl.int64)

    n = tl.load(keys_ptr + p, mask=pmask, other=-1).to(tl.int64)
    inside = pmask & (n >= 0) & (n < rows)
    n_safe = tl.where(inside, n, 0)

    x = tl.load(
        src_ptr + k * stride_sk + p64[:, None] * stride_sm + cols[None, :],
        mask=inside[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    lse = tl.load(
        out_ptr + k * stride_ok + n_safe[:, None] * stride_or + cols[None, :],
        mask=inside[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    g = tl.load(
        grad_ptr + k * stride_gk + n_safe[:, None] * stride_gr + cols[None, :],
        mask=inside[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    d = tl.where(inside[:, None] & cmask[None, :], g * tl.exp(x - lse), 0.0)
    tl.store(
        dsrc_ptr + k * stride_dk + p64[:, None] * stride_dm + cols[None, :],
        d,
        mask=pmask[:, None] & cmask[None, :],
    )


@triton_op("casmi::segment_lse_3d_fwd", mutates_args={})
def _segment_lse_3d_fwd_op(src: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    if not src.is_cuda:
        return _segment_lse_3d_fwd_cpu(src, idx, rows)
    K, M, C = src.shape
    out = torch.full((K, rows, C), -torch.inf, device=src.device, dtype=torch.float32)
    if M == 0 or rows == 0 or K == 0 or C == 0:
        return out
    src_c = src.contiguous().float()
    keys = idx.contiguous()
    offsets = torch.searchsorted(keys, torch.arange(rows + 1, device=idx.device, dtype=keys.dtype))
    blocks = triton.cdiv(M, _LSE_BLOCK)
    block_c = min(64, max(16, triton.next_power_of_2(C)))
    partial_m = torch.empty((K, blocks * 2, C), device=src.device, dtype=torch.float32)
    partial_s = torch.empty((K, blocks * 2, C), device=src.device, dtype=torch.float32)
    grid = (blocks, triton.cdiv(C, block_c), K)
    wrap_triton(_block_lse_fwd_kernel)[grid](
        src_c,
        keys,
        offsets,
        out,
        partial_m,
        partial_s,
        M,
        rows,
        C,
        src_c.stride(0),
        src_c.stride(1),
        out.stride(0),
        out.stride(1),
        partial_m.stride(0),
        BLOCK=_LSE_BLOCK,
        BLOCK_C=block_c,
        num_warps=4,
    )
    wrap_triton(_block_lse_finish_kernel)[grid](
        keys,
        offsets,
        out,
        partial_m,
        partial_s,
        rows,
        C,
        out.stride(0),
        out.stride(1),
        partial_m.stride(0),
        BLOCK=_LSE_BLOCK,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


@_segment_lse_3d_fwd_op.register_fake
def _segment_lse_3d_fwd_fake(src: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    return src.new_empty((src.shape[0], rows, src.shape[2]), dtype=torch.float32)


@_segment_lse_3d_fwd_op.register_kernel("cpu")
def _segment_lse_3d_fwd_cpu(src: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    K, M, C = src.shape
    if M == 0 or rows == 0 or K == 0 or C == 0:
        return torch.full((K, rows, C), -torch.inf, dtype=torch.float32)
    idx_l = idx.long()
    inside = (idx_l >= 0) & (idx_l < rows)
    idx_safe = idx_l.clamp(0, rows - 1)
    idx_exp = idx_safe[:, None].expand(-1, C)
    outs = []
    for k in range(K):
        s_k = src[k].float()
        s_masked = torch.where(inside[:, None], s_k, torch.full_like(s_k, -torch.inf))
        m = torch.full((rows, C), -torch.inf, dtype=torch.float32).scatter_reduce(
            0, idx_exp, s_masked, reduce="amax", include_self=True
        )
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        exp_v = torch.where(inside[:, None], torch.exp(s_k - m_safe[idx_safe]), torch.zeros_like(s_k))
        s = torch.zeros((rows, C), dtype=torch.float32).index_add(0, idx_safe, exp_v)
        has = s > 0
        outs.append(torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m_safe, -torch.inf))
    return torch.stack(outs, dim=0)


@triton_op("casmi::segment_lse_3d_bwd", mutates_args={})
def _segment_lse_3d_bwd_op(
    src: torch.Tensor, out: torch.Tensor, grad: torch.Tensor, idx: torch.Tensor, rows: int
) -> torch.Tensor:
    if not src.is_cuda:
        return _segment_lse_3d_bwd_cpu(src, out, grad, idx, rows)
    K, M, C = src.shape
    d_src = torch.empty((K, M, C), device=src.device, dtype=torch.float32)
    if M == 0 or rows == 0 or K == 0 or C == 0:
        return d_src.zero_()
    src_c = src.contiguous().float()
    out_c = out.contiguous().float()
    grad_c = grad.contiguous().float()
    keys = idx.contiguous()
    block_c = min(64, max(16, triton.next_power_of_2(C)))
    grid = (triton.cdiv(M, _LSE_BLOCK), triton.cdiv(C, block_c), K)
    wrap_triton(_block_lse_bwd_kernel)[grid](
        src_c,
        out_c,
        grad_c,
        keys,
        d_src,
        M,
        rows,
        C,
        src_c.stride(0),
        src_c.stride(1),
        out_c.stride(0),
        out_c.stride(1),
        grad_c.stride(0),
        grad_c.stride(1),
        d_src.stride(0),
        d_src.stride(1),
        BLOCK=_LSE_BLOCK,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return d_src


@_segment_lse_3d_bwd_op.register_fake
def _segment_lse_3d_bwd_fake(
    src: torch.Tensor, out: torch.Tensor, grad: torch.Tensor, idx: torch.Tensor, rows: int
) -> torch.Tensor:
    return src.new_empty(src.shape, dtype=torch.float32)


@_segment_lse_3d_bwd_op.register_kernel("cpu")
def _segment_lse_3d_bwd_cpu(
    src: torch.Tensor, out: torch.Tensor, grad: torch.Tensor, idx: torch.Tensor, rows: int
) -> torch.Tensor:
    K, M, C = src.shape
    if M == 0 or rows == 0 or K == 0 or C == 0:
        return torch.zeros((K, M, C), dtype=torch.float32)
    idx_l = idx.long()
    inside = (idx_l >= 0) & (idx_l < rows)
    idx_safe = idx_l.clamp(0, rows - 1)
    lse_p = out.index_select(1, idx_safe)
    g_p = grad.index_select(1, idx_safe)
    return torch.where(inside[None, :, None], g_p * torch.exp(src.float() - lse_p), torch.zeros_like(src.float()))


class _FusedSegmentLSE3D(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
        out = _segment_lse_3d_fwd_op(src, idx, rows)
        ctx.save_for_backward(src, out, idx)
        ctx.rows = rows
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        src, out, idx = ctx.saved_tensors
        d_src = _segment_lse_3d_bwd_op(src, out, grad, idx, ctx.rows)
        return d_src.to(src.dtype), None, None


def fused_segment_lse_nd(
    src: torch.Tensor, idx: torch.Tensor, size: int, *, presorted: bool = True
) -> torch.Tensor:
    """Exact atomic-free presorted segment logsumexp for finite 2D `(M, C)` or 3D `(K, M, C)` FP32 tensors."""
    if not presorted:
        raise ValueError("fused_segment_lse_nd requires presorted=True")
    if src.dim() == 2:
        return _FusedSegmentLSE3D.apply(src.unsqueeze(0), idx, int(size)).squeeze(0)
    if src.dim() == 3:
        return _FusedSegmentLSE3D.apply(src, idx, int(size))
    raise ValueError(f"fused_segment_lse_nd expects 2D or 3D src, got shape {tuple(src.shape)}")
