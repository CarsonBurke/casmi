"""SM75+ Triton FlashAttention over contiguous disjoint fragment runs with optional 128-bit DAG masks.

Supports all three `FragmentCascadeBlock` inference modes in one zero-allocation, zero-sync,
bitwise-deterministic FlashAttention kernel on Turing (Kaggle T4 SM75) through Blackwell (SM120):
  - `dag_mode=0` (`exact_dag=False`): pure intra-run self-attention (SpecUni, Omni/E2E-v2, Forward-v4.0)
  - `dag_mode=1` (`exact_dag=True`): 4-head 128-bit structural DAG mask (child, parent, disjoint, full)
  - `dag_mode=2` (`exact_dag="hybrid"`): 2+2 hybrid DAG mask (child, parent, full, full; Forward-v5 & v4.5)

Never materializes `(R, H, L, L)` masks or padded `(R, L_max, H, D)` buffers (0 MiB attention matrix VRAM),
requires zero host-GPU synchronization, and works cleanly under `torch.use_deterministic_algorithms(True)`.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_LOG2_E = 1.4426950408889634


def query_tile_for_head_dim(head_dim: int) -> int:
    """Query tile size matching `_dag_run_flash_fwd_kernel`'s `BLOCK_M` for SM75 48 KiB smem safety."""
    return 32 if int(head_dim) >= 128 else 64


class RunTilePlan(tuple):
    """4-tuple `(q_start, q_end, k_start, k_end)` carrying its `query_tile` for zero-sync bounds checks."""

    query_tile: int

    def __new__(
        cls,
        q_start: torch.Tensor,
        q_end: torch.Tensor,
        k_start: torch.Tensor,
        k_end: torch.Tensor,
        query_tile: int,
    ) -> RunTilePlan:
        obj = super().__new__(cls, (q_start, q_end, k_start, k_end))
        obj.query_tile = int(query_tile)
        return obj


def build_run_tile_plan(
    run: torch.Tensor,
    valid: torch.Tensor,
    max_runs: int,
    *,
    query_tile: int = 64,
) -> RunTilePlan:
    """Device-only, zero-sync tile plan `(q_start, q_end, k_start, k_end)` for `triton_dag_run_attention`.

    Each valid run `[s, e)` is partitioned into tiles of at most `query_tile` queries sharing the full
    contiguous key span `[s, e)`. Empty tiles have `q_end <= q_start` and padding tiles have `k_end == 0`
    so the Triton kernel handles them without any CPU-GPU sync.
    """
    n = run.numel()
    dev = run.device
    if n == 0:
        empty = torch.empty(0, dtype=torch.int32, device=dev)
        return RunTilePlan(empty, empty, empty, empty, query_tile)

    i = torch.arange(n, dtype=torch.int32, device=dev)
    tile_start = i.remainder(query_tile) == 0
    tile_start[1:] |= run[1:] != run[:-1]
    tile = tile_start.cumsum(0, dtype=torch.int32) - 1
    max_tiles = min(n, max(1, int(max_runs)) + (n - 1) // query_tile + 1)
    q_bounds = torch.searchsorted(
        tile,
        torch.arange(max_tiles + 1, device=dev, dtype=torch.int32),
        out_int32=True,
    )
    q_start = q_bounds[:-1]
    q_end = q_bounds[1:]
    safe_start = q_start.clamp_max(n - 1)
    tile_run = run[safe_start]
    key_first = torch.searchsorted(run, tile_run, out_int32=True)
    key_end = torch.searchsorted(run, tile_run, out_int32=True, right=True)
    real_tile = valid[safe_start] & (q_end > q_start)
    # Encode non-real (padding) tiles with k_end = 0 so the kernel zeros out[q_start:q_end] cleanly.
    k_start = torch.where(real_tile, key_first, torch.zeros_like(key_first))
    k_end = torch.where(real_tile, key_end, torch.zeros_like(key_end))
    return RunTilePlan(q_start.contiguous(), q_end.contiguous(), k_start.contiguous(), k_end.contiguous(), query_tile)


@triton.jit
def _dag_run_flash_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    lo_ptr,
    hi_ptr,
    out_ptr,
    q_start_ptr,
    q_end_ptr,
    k_start_ptr,
    k_end_ptr,
    stride_qn,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_on,
    stride_oh,
    qk_scale,
    DAG_MODE: tl.constexpr,  # 0 = same_run, 1 = exact_dag (4-head), 2 = hybrid (2+2)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    tile_id = tl.program_id(0)
    h = tl.program_id(1)

    qs = tl.load(q_start_ptr + tile_id)
    qe = tl.load(q_end_ptr + tile_id)
    if qs >= qe:
        return

    ks = tl.load(k_start_ptr + tile_id)
    ke = tl.load(k_end_ptr + tile_id)

    m_offs = qs + tl.arange(0, BLOCK_M)
    m_mask = m_offs < qe
    d_offs = tl.arange(0, HEAD_DIM)
    m64 = m_offs.to(tl.int64)
    h64 = h.to(tl.int64)

    # Padding tile: zero output directly without touching K/V
    if ks >= ke:
        zeros = tl.zeros((BLOCK_M, HEAD_DIM), dtype=out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + m64[:, None] * stride_on + h64 * stride_oh + d_offs[None, :],
            zeros,
            mask=m_mask[:, None],
        )
        return

    q = tl.load(
        q_ptr + m64[:, None] * stride_qn + h64 * stride_qh + d_offs[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    n_arange = tl.arange(0, BLOCK_N)
    neg_inf = float("-inf")

    if DAG_MODE == 0:
        # Pure same_run FlashAttention (zero DAG mask overhead!)
        for k0 in range(ks, ke, BLOCK_N):
            n_offs = k0 + n_arange
            n_mask = n_offs < ke
            n64 = n_offs.to(tl.int64)
            k = tl.load(
                k_ptr + n64[:, None] * stride_kn + h64 * stride_kh + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + n64[:, None] * stride_vn + h64 * stride_vh + d_offs[None, :],
                mask=n_mask[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            qk_m = tl.where(n_mask[None, :], qk, neg_inf)
            m_blk = tl.max(qk_m, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(n_mask[None, :], tl.math.exp2(qk_m - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new
    else:
        ht = h & 3
        use_child = ht == 0
        use_parent = ht == 1
        use_disj = (DAG_MODE == 1) & (ht == 2)
        use_dag = use_child | use_parent | use_disj

        if use_dag:
            lq = tl.load(lo_ptr + m64, mask=m_mask, other=0)
            hq = tl.load(hi_ptr + m64, mask=m_mask, other=0)
            for k0 in range(ks, ke, BLOCK_N):
                n_offs = k0 + n_arange
                n_mask = n_offs < ke
                n64 = n_offs.to(tl.int64)
                k = tl.load(
                    k_ptr + n64[:, None] * stride_kn + h64 * stride_kh + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    v_ptr + n64[:, None] * stride_vn + h64 * stride_vh + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                )
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
                lk = tl.load(lo_ptr + n64, mask=n_mask, other=0)
                hk = tl.load(hi_ptr + n64, mask=n_mask, other=0)
                same_pos = m_offs[:, None] == n_offs[None, :]
                if use_child:
                    dag_ok = (((lk[None, :] & (~lq[:, None])) == 0) & ((hk[None, :] & (~hq[:, None])) == 0)) | same_pos
                elif use_parent:
                    dag_ok = (((lq[:, None] & (~lk[None, :])) == 0) & ((hq[:, None] & (~hk[None, :])) == 0)) | same_pos
                else:
                    dag_ok = (((lq[:, None] & lk[None, :]) == 0) & ((hq[:, None] & hk[None, :]) == 0)) | same_pos
                mask = n_mask[None, :] & dag_ok
                qk_m = tl.where(mask, qk, neg_inf)
                m_blk = tl.max(qk_m, axis=1)
                has_any = m_blk > -1.0e29
                m_new = tl.where(has_any, tl.maximum(m_i, m_blk), m_i)
                alpha = tl.where(has_any, tl.math.exp2(m_i - m_new), 1.0)
                p = tl.where(mask & has_any[:, None], tl.math.exp2(qk_m - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
                m_i = m_new
        else:
            # Hybrid ht>=2 or exact_dag ht==3: pure same_run FlashAttention (zero DAG bitmask!)
            for k0 in range(ks, ke, BLOCK_N):
                n_offs = k0 + n_arange
                n_mask = n_offs < ke
                n64 = n_offs.to(tl.int64)
                k = tl.load(
                    k_ptr + n64[:, None] * stride_kn + h64 * stride_kh + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                )
                v = tl.load(
                    v_ptr + n64[:, None] * stride_vn + h64 * stride_vh + d_offs[None, :],
                    mask=n_mask[:, None],
                    other=0.0,
                )
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
                qk_m = tl.where(n_mask[None, :], qk, neg_inf)
                m_blk = tl.max(qk_m, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(n_mask[None, :], tl.math.exp2(qk_m - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
                m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1.0e-30)
    tl.store(
        out_ptr + m64[:, None] * stride_on + h64 * stride_oh + d_offs[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


def triton_dag_run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    lo: torch.Tensor | None = None,
    hi: torch.Tensor | None = None,
    exact_dag: bool | str = False,
) -> torch.Tensor:
    """Run SM75+ Triton FlashAttention over contiguous fragment runs.

    Args:
        q, k, v: `(N, H, HD)` CUDA float16/bfloat16 tensors (HD in {16, 32, 64, 128}).
        plan: `(q_start, q_end, k_start, k_end)` from `build_run_tile_plan` with matching `query_tile`.
        lo, hi: `(N,)` int64 128-bit fragment atom masks (required when `exact_dag` is truthy).
        exact_dag: `False`, `True`, or `"hybrid"`.
    Returns:
        `(N, H, HD)` tensor in `v.dtype` with invalid/padding slots strictly `0.0`.
    """
    N, H, HD = q.shape
    if N == 0:
        return torch.empty_like(v)
    if HD not in (16, 32, 64, 128):
        raise ValueError(f"triton_dag_run_attention requires head_dim in (16, 32, 64, 128), got {HD}")
    q_start, q_end, k_start, k_end = plan
    n_tiles = int(q_start.numel())
    if n_tiles == 0:
        return torch.zeros_like(v)

    if exact_dag is True:
        dag_mode = 1
    elif exact_dag == "hybrid":
        dag_mode = 2
    elif exact_dag is False:
        dag_mode = 0
    else:
        raise ValueError(f"unknown exact_dag={exact_dag!r}")

    if dag_mode != 0:
        if lo is None or hi is None:
            raise ValueError("exact_dag requires lo and hi 128-bit masks")
        lo_c = lo.contiguous()
        hi_c = hi.contiguous()
    else:
        # Unused by kernel when DAG_MODE == 0; pass valid int64 tensor for pointer typing
        lo_c = torch.empty(1, dtype=torch.int64, device=q.device)
        hi_c = lo_c

    work_dtype = v.dtype
    q_c = q.to(work_dtype)
    k_c = k.to(work_dtype)
    v_c = v
    if q_c.stride(-1) != 1:
        q_c = q_c.contiguous()
    if k_c.stride(-1) != 1:
        k_c = k_c.contiguous()
    if v_c.stride(-1) != 1:
        v_c = v_c.contiguous()
    # Allocate in (H, N, HD) layout so sequence-contiguous stores align with (1, H, N, HD) callers without a copy!
    out = torch.empty((H, N, HD), device=v.device, dtype=work_dtype).transpose(0, 1)

    # Tile sizing tuned for SM75 T4 (48 KiB default smem) through SM120 5090
    if HD <= 32:
        block_m, block_n, num_warps, num_stages = 64, 64, 4, 2
    elif HD == 64:
        block_m, block_n, num_warps, num_stages = 64, 32, 4, 2
    else:
        sm_major = torch.cuda.get_device_capability(q.device)[0]
        block_m, block_n, num_warps, num_stages = 32, 32, 4, (2 if sm_major >= 8 else 1)
    if isinstance(plan, RunTilePlan) and plan.query_tile > block_m:
        raise ValueError(
            f"RunTilePlan.query_tile ({plan.query_tile}) exceeds kernel BLOCK_M ({block_m}) for head_dim={HD}; "
            "build plan with query_tile_for_head_dim(head_dim)"
        )

    qk_scale = (1.0 / math.sqrt(float(HD))) * _LOG2_E
    grid = (n_tiles, H)
    _dag_run_flash_fwd_kernel[grid](
        q_c,
        k_c,
        v_c,
        lo_c,
        hi_c,
        out,
        q_start,
        q_end,
        k_start,
        k_end,
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        v_c.stride(0),
        v_c.stride(1),
        out.stride(0),
        out.stride(1),
        qk_scale,
        DAG_MODE=dag_mode,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=HD,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
