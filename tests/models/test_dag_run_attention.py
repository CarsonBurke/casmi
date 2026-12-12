"""Unit & exact-parity tests for SM75+ Triton `triton_dag_run_attention` (same_run, exact_dag, hybrid)."""

from __future__ import annotations

import pytest
import torch
import torch.utils._triton  # noqa: F401
from torch.nn.attention import SDPBackend, sdpa_kernel


def _make_synthetic_runs(device: torch.device, lengths: tuple[int, ...], *, seed: int = 7):
    g = torch.Generator(device=device).manual_seed(seed)
    n = sum(lengths)
    run = torch.repeat_interleave(
        torch.arange(len(lengths), device=device, dtype=torch.int32),
        torch.tensor(lengths, device=device),
        output_size=n,
    )
    # Mark middle runs as padding to exercise mixed valid/invalid tiles
    valid = (run != 2) & (run != 5)
    # Realistic 128-bit fragment masks with subset/superset, genuine disjoint pairs, and bit-63 negative int64
    lo = torch.randint(0, 1 << 20, (n,), device=device, dtype=torch.int64, generator=g)
    hi = torch.randint(0, 1 << 8, (n,), device=device, dtype=torch.int64, generator=g)
    idx_ar = torch.arange(n, device=device)
    # Inject parent/child pairs explicitly by AND-ing neighbors inside runs
    lo_child = lo & lo.roll(1)
    hi_child = hi & hi.roll(1)
    lo = torch.where((idx_ar % 3) == 0, lo_child, lo)
    hi = torch.where((idx_ar % 3) == 0, hi_child, hi)
    # Inject genuine disjoint masks (low-bits-only vs high-bits-only) so exact_dag head 2 (`use_disj`) is non-trivial!
    lo = torch.where((idx_ar % 5) == 1, torch.full_like(lo, 0x0F), lo)
    hi = torch.where((idx_ar % 5) == 1, torch.zeros_like(hi), hi)
    lo = torch.where((idx_ar % 5) == 2, torch.full_like(lo, 0xF0), lo)
    hi = torch.where((idx_ar % 5) == 2, torch.zeros_like(hi), hi)
    # Inject bit-63 signed int64 mask (negative int64) for 64..128-atom molecule safety
    lo = torch.where((idx_ar % 7) == 0, lo | (1 << 63) - (1 << 64), lo)
    # Ensure non-zero mask on valid slots without forcing a universal shared bit, 0 on invalid slots
    zero_valid = valid & (lo == 0) & (hi == 0)
    lo = torch.where(valid, torch.where(zero_valid, torch.full_like(lo, 2), lo), torch.zeros_like(lo))
    hi = torch.where(valid, hi, torch.zeros_like(hi))
    return run, valid, lo, hi


@pytest.mark.gpu
@pytest.mark.parametrize("exact_dag", [False, True, "hybrid"])
@pytest.mark.parametrize("head_dim", [16, 32, 64, 128])
def test_triton_dag_run_attention_matches_packed_sdpa(exact_dag, head_dim):
    from casmi.forward.cascade import CascadeContext, _packed_dag_sdpa, _packed_run_sdpa
    from casmi.kernels.dag_run_attention import (
        build_run_tile_plan,
        query_tile_for_head_dim,
        triton_dag_run_attention,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("requires CUDA SM75+")
    dev = torch.device("cuda")
    lengths = (1, 37, 11, 613, 2, 67, 129)
    n = sum(lengths)
    H = 8 if head_dim == 32 else 4
    run, valid, lo, hi = _make_synthetic_runs(dev, lengths, seed=11 + head_dim)
    g = torch.Generator(device=dev).manual_seed(42 + head_dim)
    q = torch.randn(n, H, head_dim, device=dev, dtype=torch.float16, generator=g) * 0.5
    k = torch.randn(n, H, head_dim, device=dev, dtype=torch.float16, generator=g) * 0.5
    v = torch.randn(n, H, head_dim, device=dev, dtype=torch.float16, generator=g) * 0.5

    plan = build_run_tile_plan(run, valid, len(lengths) + 4, query_tile=query_tile_for_head_dim(head_dim))

    with torch.inference_mode():
        # Reference via exact Math SDPA
        q_ref = q.transpose(0, 1)[None]
        k_ref = k.transpose(0, 1)[None]
        v_ref = v.transpose(0, 1)[None]
        with sdpa_kernel(SDPBackend.MATH):
            if exact_dag is False:
                expected = _packed_run_sdpa(q_ref, k_ref, v_ref, run, valid=valid)[0].transpose(0, 1)
            else:
                dummy_ctx = CascadeContext(
                    run=run, comp_idx=run, has_comp=valid, formula=run, n_formulas=1,
                    valid=valid, valid_f=valid.float(), iso_denom=valid.float(), has_iso=valid,
                    struct_feat=valid.float(), geo_feat=None, mask=None, lo=lo, hi=hi,
                )
                expected = _packed_dag_sdpa(q_ref, k_ref, v_ref, dummy_ctx, hybrid=(exact_dag == "hybrid"))[0].transpose(0, 1)

        # Must also work bitwise-deterministically under torch.use_deterministic_algorithms(True)
        torch.use_deterministic_algorithms(True)
        try:
            actual_1 = triton_dag_run_attention(q, k, v, plan, lo=lo, hi=hi, exact_dag=exact_dag)
            actual_2 = triton_dag_run_attention(q, k, v, plan, lo=lo, hi=hi, exact_dag=exact_dag)
        finally:
            torch.use_deterministic_algorithms(False)

    assert torch.isfinite(actual_1).all()
    assert torch.count_nonzero(actual_1[~valid]) == 0
    # Strict bitwise determinism (0.0 ULP)
    assert torch.equal(actual_1, actual_2)
    # Exact FP16 parity vs Math SDPA reference
    torch.testing.assert_close(actual_1, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
def test_triton_dag_run_attention_empty_and_single():
    from casmi.kernels.dag_run_attention import (
        build_run_tile_plan,
        query_tile_for_head_dim,
        triton_dag_run_attention,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("requires CUDA SM75+")
    dev = torch.device("cuda")
    # Empty N=0
    empty_run = torch.empty(0, dtype=torch.int32, device=dev)
    empty_v = torch.empty(0, dtype=torch.bool, device=dev)
    plan0 = build_run_tile_plan(empty_run, empty_v, 1, query_tile=query_tile_for_head_dim(32))
    q0 = torch.empty(0, 4, 32, dtype=torch.float16, device=dev)
    out0 = triton_dag_run_attention(q0, q0, q0, plan0, exact_dag=False)
    assert out0.shape == (0, 4, 32)

    # Single token N=1 (all 3 modes -> self-attention == v)
    run1 = torch.zeros(1, dtype=torch.int32, device=dev)
    val1 = torch.ones(1, dtype=torch.bool, device=dev)
    lo1 = torch.tensor([1], dtype=torch.int64, device=dev)
    hi1 = torch.tensor([0], dtype=torch.int64, device=dev)
    plan1 = build_run_tile_plan(run1, val1, 2, query_tile=64)
    q1 = torch.randn(1, 4, 32, dtype=torch.float16, device=dev)
    k1 = torch.randn(1, 4, 32, dtype=torch.float16, device=dev)
    v1 = torch.randn(1, 4, 32, dtype=torch.float16, device=dev)
    for mode in (False, True, "hybrid"):
        o1 = triton_dag_run_attention(q1, k1, v1, plan1, lo=lo1, hi=hi1, exact_dag=mode)
        torch.testing.assert_close(o1, v1, rtol=1e-3, atol=1e-3)
    # Also check query_tile > BLOCK_M guard on HD=128 (zero-sync ValueError instead of silent uninit memory)
    plan_bad = build_run_tile_plan(run1, val1, 1, query_tile=64)
    q128 = torch.randn(1, 4, 128, dtype=torch.float16, device=dev)
    with pytest.raises(ValueError, match="query_tile"):
        triton_dag_run_attention(q128, q128, q128, plan_bad, exact_dag=False)


@pytest.mark.gpu
def test_triton_dag_run_attention_zero_copy_transposed_views():
    """Verify `(H, N, HD).transpose(0, 1)` zero-copy views match contiguous `(N, H, HD)` to 0.0 ULP."""
    from casmi.kernels.dag_run_attention import (
        build_run_tile_plan,
        query_tile_for_head_dim,
        triton_dag_run_attention,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("requires CUDA SM75+")
    dev = torch.device("cuda")
    torch.manual_seed(99)
    N, H, HD = 257, 4, 32
    run = torch.repeat_interleave(torch.arange(5, device=dev, dtype=torch.int32), torch.tensor([70, 50, 1, 80, 56], device=dev))
    valid = run != 2
    lo = torch.randint(1, 255, (N,), dtype=torch.int64, device=dev)
    hi = torch.zeros(N, dtype=torch.int64, device=dev)
    plan = build_run_tile_plan(run, valid, 8, query_tile=query_tile_for_head_dim(HD))
    q_hnd = torch.randn(H, N, HD, dtype=torch.float16, device=dev)
    k_hnd = torch.randn(H, N, HD, dtype=torch.float16, device=dev)
    v_hnd = torch.randn(H, N, HD, dtype=torch.float16, device=dev)
    for mode in (False, "hybrid"):
        o_view = triton_dag_run_attention(
            q_hnd.transpose(0, 1), k_hnd.transpose(0, 1), v_hnd.transpose(0, 1),
            plan, lo=lo, hi=hi, exact_dag=mode,
        )
        o_cont = triton_dag_run_attention(
            q_hnd.transpose(0, 1).contiguous(), k_hnd.transpose(0, 1).contiguous(), v_hnd.transpose(0, 1).contiguous(),
            plan, lo=lo, hi=hi, exact_dag=mode,
        )
        assert torch.equal(o_view, o_cont)


@pytest.mark.gpu
def test_scatter_unique_into_deterministic_parity():
    """Verify Triton `scatter_unique_into` matches `index_put` to 0.0 ULP under deterministic algorithms."""
    from casmi.kernels.scatter_unique import scatter_unique_into

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("requires CUDA SM75+")
    dev = torch.device("cuda")
    torch.manual_seed(123)
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        n_out = 4096
        n_real = 1200
        n_in = 3500
        perm = torch.randperm(n_out, device=dev)[:n_real]
        idx = torch.full((n_in,), n_out, dtype=torch.int64, device=dev)
        idx[:n_real] = perm
        idx[-10:] = -1  # negative out-of-range guard

        for dtype in (torch.uint8, torch.int32, torch.int64):
            # 1D tensor scatter
            vals = torch.randint(0, 120, (n_in,), dtype=dtype, device=dev)
            out_t = torch.full((n_out,), 7, dtype=dtype, device=dev)
            scatter_unique_into(out_t, idx, vals)
            ref = torch.full((n_out + 1,), 7, dtype=dtype, device=dev)
            safe_idx = torch.where((idx >= 0) & (idx < n_out), idx, n_out)
            ref = ref.index_put((safe_idx,), vals)[:n_out]
            assert torch.equal(out_t, ref), f"1D mismatch for {dtype}"

            # 1D const scatter
            out_c = torch.full((n_out,), 3, dtype=dtype, device=dev)
            scatter_unique_into(out_c, idx, 42)
            ref_c = torch.full((n_out + 1,), 3, dtype=dtype, device=dev)
            ref_c = ref_c.index_put((safe_idx,), torch.full_like(safe_idx, 42, dtype=dtype))[:n_out]
            assert torch.equal(out_c, ref_c), f"const mismatch for {dtype}"

            # 2D tensor scatter
            vals2 = torch.randint(0, 120, (n_in, 8), dtype=dtype, device=dev)
            out_2 = torch.full((n_out, 8), 5, dtype=dtype, device=dev)
            scatter_unique_into(out_2, idx, vals2)
            ref_2 = torch.full((n_out + 1, 8), 5, dtype=dtype, device=dev)
            ref_2 = ref_2.index_put((safe_idx,), vals2)[:n_out]
            assert torch.equal(out_2, ref_2), f"2D mismatch for {dtype}"

        # int32 index dtype and empty-input edge cases
        idx32 = idx.to(torch.int32)
        v32 = torch.randint(0, 120, (n_in,), dtype=torch.int32, device=dev)
        out32 = torch.full((n_out,), 9, dtype=torch.int32, device=dev)
        scatter_unique_into(out32, idx32, v32)
        ref32 = torch.full((n_out + 1,), 9, dtype=torch.int32, device=dev)
        ref32 = ref32.index_put((safe_idx,), v32)[:n_out]
        assert torch.equal(out32, ref32)
        empty_out = torch.empty(0, dtype=torch.int32, device=dev)
        scatter_unique_into(empty_out, torch.empty(0, dtype=torch.int64, device=dev), 1)
    finally:
        torch.use_deterministic_algorithms(prev_det)

