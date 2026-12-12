"""Zero-sync, bitwise-deterministic Triton scatter for unique-destination ragged-batch expansion.

In `casmi.e2s.gpumatch.expand`, every real element maps to a unique destination `< n_out`, while
padding elements map to sentinel `n_out` (discarded). Under `torch.use_deterministic_algorithms(True)`,
PyTorch's CUDA `Tensor.index_put` serializes/sorts the hundreds of thousands of padding collisions on
the throwaway sentinel index `n_out`, costing ~880 ms per query on E2E-v2 batches (`SL ~ 475k`).
These Triton kernels drop out-of-range (`idx < 0` or `idx >= n_out`) writes in registers without ever
touching a sentinel slot, running in ~0.02 ms with exact 0.0 ULP bitwise determinism.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_unique_1d_kernel(
    out_ptr,
    idx_ptr,
    val_ptr,
    n_out,
    n_in,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_in
    offs64 = offs.to(tl.int64)
    idx = tl.load(idx_ptr + offs64, mask=m, other=n_out)
    ok = m & (idx >= 0) & (idx < n_out)
    idx64 = idx.to(tl.int64)
    val = tl.load(val_ptr + offs64, mask=ok)
    tl.store(out_ptr + idx64, val, mask=ok)


@triton.jit
def _scatter_unique_const_1d_kernel(
    out_ptr,
    idx_ptr,
    const_val,
    n_out,
    n_in,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_in
    offs64 = offs.to(tl.int64)
    idx = tl.load(idx_ptr + offs64, mask=m, other=n_out)
    ok = m & (idx >= 0) & (idx < n_out)
    idx64 = idx.to(tl.int64)
    val = (tl.zeros((BLOCK,), dtype=tl.int64) + const_val).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + idx64, val, mask=ok)


@triton.jit
def _scatter_unique_2d_kernel(
    out_ptr,
    idx_ptr,
    val_ptr,
    n_out,
    n_in,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_in
    offs64 = offs.to(tl.int64)
    idx = tl.load(idx_ptr + offs64, mask=m, other=n_out)
    ok = m & (idx >= 0) & (idx < n_out)
    idx64 = idx.to(tl.int64)
    for d in tl.static_range(0, D):
        val = tl.load(val_ptr + offs64 * D + d, mask=ok)
        tl.store(out_ptr + idx64 * D + d, val, mask=ok)


def scatter_unique_into(
    out: torch.Tensor,
    index: torch.Tensor,
    values: torch.Tensor | int,
) -> torch.Tensor:
    """Write `values` into `out[index]` for all `0 <= index < out.shape[0]`, dropping out-of-range indices.

    Caller guarantees all in-range entries of `index` are distinct (so writes are race-free and 0.0 ULP
    bitwise deterministic). `out` must be 1D `(n_out,)` or contiguous 2D `(n_out, D)`.
    """
    if not out.is_contiguous():
        raise ValueError("scatter_unique_into requires contiguous out tensor")
    n_in = int(index.numel())
    n_out = int(out.shape[0])
    if n_in == 0 or n_out == 0:
        return out
    idx_c = index.reshape(-1)
    if idx_c.dtype not in (torch.int32, torch.int64):
        idx_c = idx_c.long()
    if not idx_c.is_contiguous():
        idx_c = idx_c.contiguous()

    block = 1024
    grid = ((n_in + block - 1) // block,)
    if out.ndim == 1:
        if isinstance(values, int):
            _scatter_unique_const_1d_kernel[grid](out, idx_c, int(values), n_out, n_in, BLOCK=block)
        else:
            val_c = values.reshape(-1).to(out.dtype)
            if val_c.numel() != n_in:
                raise ValueError(f"1D scatter values numel ({val_c.numel()}) != index numel ({n_in})")
            if not val_c.is_contiguous():
                val_c = val_c.contiguous()
            _scatter_unique_1d_kernel[grid](out, idx_c, val_c, n_out, n_in, BLOCK=block)
    elif out.ndim == 2:
        assert isinstance(values, torch.Tensor), "2D scatter expects tensor values"
        D = int(out.shape[1])
        val_c = values.reshape(n_in, D).to(out.dtype)
        if not val_c.is_contiguous():
            val_c = val_c.contiguous()
        _scatter_unique_2d_kernel[grid](out, idx_c, val_c, n_out, n_in, D=D, BLOCK=block)
    else:
        raise ValueError(f"scatter_unique_into supports 1D/2D out, got shape {tuple(out.shape)}")
    return out
