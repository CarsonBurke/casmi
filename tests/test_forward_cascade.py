"""Unit tests for native-BF16 inter-fragment cascade competition (`casmi.forward.cascade`)."""

from __future__ import annotations

import pytest
import torch

from casmi.forward.cascade import (
    GEO_PROJ_DIM,
    CascadeContext,
    FragmentCascadeBlock,
    _build_byte_table,
    _full_mol_masks,
    project_masks,
)
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.train import hidden_matrices
from casmi.training import EMA, make_optimizers
from scripts.fwd_cascade.train import OptCfg, verify_optimizers


def _bits_from_words(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(64, dtype=torch.int64, device=lo.device)
    b_lo = ((lo[:, None] >> shifts) & 1).float()
    b_hi = ((hi[:, None] >> shifts) & 1).float()
    return torch.cat((b_lo, b_hi), dim=-1)


def test_full_mol_masks_edge_cases():
    counts = torch.tensor([0, 1, 4, 63, 64, 65, 127, 128], dtype=torch.int32)
    lo, hi = _full_mol_masks(counts)
    bits = _bits_from_words(lo, hi)
    for i, n in enumerate(counts.tolist()):
        expected = torch.zeros(128)
        expected[:n] = 1.0
        assert torch.equal(bits[i], expected), f"mismatch for n={n}"


def test_project_masks_matches_dense_matmul_including_sign_bit():
    table = _build_byte_table(GEO_PROJ_DIM)
    # Reconstruct P directly from single-bit lookups and check arbitrary 128-bit masks including bit 63 & bit 127.
    lo_eye = torch.cat([torch.ones(64, dtype=torch.int64) << torch.arange(64), torch.zeros(64, dtype=torch.int64)])
    hi_eye = torch.cat([torch.zeros(64, dtype=torch.int64), torch.ones(64, dtype=torch.int64) << torch.arange(64)])
    P = project_masks(lo_eye, hi_eye, table)  # (128, GEO_PROJ_DIM)
    assert P.shape == (128, GEO_PROJ_DIM)

    rng = torch.Generator().manual_seed(7)
    lo = torch.randint(-2**62, 2**62, (64,), generator=rng, dtype=torch.int64)
    hi = torch.randint(-2**62, 2**62, (64,), generator=rng, dtype=torch.int64)
    lo[0], hi[0] = -1, -1  # all 128 bits set (sign bits included)
    lo[1], hi[1] = -(1 << 63), -(1 << 63)  # sign bits only (int64 min)
    lo[2], hi[2] = 0, 0

    fast = project_masks(lo, hi, table)
    dense = _bits_from_words(lo, hi) @ P
    torch.testing.assert_close(fast, dense, atol=1e-5, rtol=1e-5)


def test_complement_and_isomer_context_exact():
    # Two molecules + padding:
    # Mol 0 (4 atoms: bits 0..3):
    #   slot 0: {0,1,2,3} (precursor, formula 0, cuts 0) -> no complement
    #   slot 1: {0,1} (formula 1, cuts 1) -> complement is slot 2 {2,3}
    #   slot 2: {2,3} (formula 2, cuts 1) -> complement is slot 1 {0,1}
    #   slot 3: {1,2} (formula 2, cuts 2) -> isomer with slot 2, no complement in table
    # Mol 1 (3 atoms: bits 0..2):
    #   slot 4: {0} (formula 3, cuts 1) -> complement is slot 5 {1,2}
    #   slot 5: {1,2} (formula 4, cuts 1) -> complement is slot 4 {0}
    # Padding slots 6, 7: lo=0, hi=0
    lo = torch.tensor([0b1111, 0b0011, 0b1100, 0b0110, 0b001, 0b110, 0, 0], dtype=torch.int64)
    hi = torch.zeros_like(lo)
    frag_mol = torch.tensor([0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.int32)
    mol_atoms = torch.tensor([4, 3], dtype=torch.int32)
    frag_formula = torch.tensor([0, 1, 2, 2, 3, 4, 0, 0], dtype=torch.int32)
    frag_cuts = torch.tensor([0, 1, 1, 2, 1, 1, 0, 0], dtype=torch.uint8)
    table = _build_byte_table(GEO_PROJ_DIM)

    ctx = CascadeContext.build(frag_mol, lo, hi, mol_atoms, frag_formula, frag_cuts, chunk_len=4, n_mols=2,
                               n_formulas=5, byte_table=table)
    assert ctx.has_comp.tolist() == [False, True, True, False, True, True, False, False]
    assert ctx.comp_idx[1].item() == 2 and ctx.comp_idx[2].item() == 1
    assert ctx.comp_idx[4].item() == 5 and ctx.comp_idx[5].item() == 4
    # Formula 2 has slots 2 and 3 (isomeric competitors); others have 0 other competitors.
    assert ctx.has_iso.tolist() == [False, False, True, True, False, False, False, False]
    assert ctx.iso_denom[2].item() == 1.0 and ctx.iso_denom[3].item() == 1.0


def test_cascade_block_zero_init_identity_and_gradients():
    torch.manual_seed(0)
    lo = torch.tensor([0b1111, 0b0011, 0b1100, 0b0110, 0b001, 0b110, 0, 0], dtype=torch.int64)
    hi = torch.zeros_like(lo)
    frag_mol = torch.tensor([0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.int32)
    mol_atoms = torch.tensor([4, 3], dtype=torch.int32)
    frag_formula = torch.tensor([0, 1, 2, 2, 3, 4, 0, 0], dtype=torch.int32)
    frag_cuts = torch.tensor([0, 1, 1, 2, 1, 1, 0, 0], dtype=torch.uint8)
    table = _build_byte_table(GEO_PROJ_DIM)
    ctx = CascadeContext.build(frag_mol, lo, hi, mol_atoms, frag_formula, frag_cuts, chunk_len=4, n_mols=2,
                               n_formulas=5, byte_table=table)

    block = FragmentCascadeBlock(d=16, heads=4, ffn_mult=2, zero_init=True)
    x = torch.randn(8, 16, requires_grad=True)
    y = block(x, ctx)
    torch.testing.assert_close(y, x, atol=0.0, rtol=0.0)

    # Test exact step-1 regime: output projections non-zero while geo_q and geo_k are still identically zero!
    with torch.no_grad():
        block.local_out.weight.normal_(std=0.1)
        block.out.weight.normal_(std=0.1)
        block.ffn[-1].weight.normal_(std=0.1)
    assert block.geo_q.weight.abs().sum().item() == 0.0 and block.geo_k.weight.abs().sum().item() == 0.0
    y2 = block(x, ctx)
    y2.pow(2).sum().backward()
    for name, p in block.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {name}"
        assert p.grad.abs().sum().item() > 0, f"zero grad for {name}"


def test_forward_config_and_normuon_integration_cpu(deny_cuda):
    with pytest.raises(ValueError, match="frag_cascade"):
        ForwardConfig(d_model=16, d_pair=8, n_heads=4, n_layers=2, frag_layers=0, frag_cascade=True)
    cfg = ForwardConfig(d_model=32, d_pair=16, n_heads=4, n_layers=2, frag_layers=2, frag_heads=4,
                        frag_cascade=True, library=False, noise_gate="peak", n_adducts=4)
    net = ForwardModel(cfg)
    assert len(net.frag_set) == 2
    assert isinstance(net.frag_set[0], FragmentCascadeBlock)
    params = [p for p in net.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(net) if p.requires_grad]
    # Verify cascade hidden matrices are routed to NorMuon.
    hidden_ids = {id(p) for p in hidden}
    for block in net.frag_set:
        for lin in (block.local_in, block.local_out, block.qkv, block.geo_q, block.geo_k, block.out,
                    block.ffn[0], block.ffn[2]):
            assert id(lin.weight) in hidden_ids

    from casmi.optim import _normuon_update

    opts = make_optimizers(net, hidden, OptCfg(), stacked=False)
    for opt in opts:
        if hasattr(opt, "_normuon_step"):
            opt._normuon_step = _normuon_update
        if isinstance(opt, torch.optim.AdamW):
            opt._accelerator_graph_capture_health_check = lambda: None
            for g in opt.param_groups:
                g["capturable"] = False
                g["fused"] = False
                g["lr"] = float(g["lr"])
    ema = EMA(params, decay=0.99, fused=False)
    for step in range(1, 4):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for p in params:
            p.grad = torch.randn_like(p) * 0.01
        for opt in opts:
            opt.step()
        ema.update()
        counts = verify_optimizers(opts, ema, step)
        assert counts["adamw_step"] == step and counts["ema"] == step and counts["muon_params"] == len(hidden)
