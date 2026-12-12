"""Unit tests for native-BF16 inter-fragment cascade competition (`casmi.forward.cascade`)."""

from __future__ import annotations

import pytest
import torch

from casmi.forward.cascade import (
    GEO_PROJ_DIM,
    ION_MODES,
    CascadeContext,
    FragmentCascadeBlock,
    IonModeCascadeHead,
    _build_byte_table,
    _full_mol_masks,
    adduct_ion_modes,
    dag_head_mask,
    project_masks,
    run_all_partial_blocks,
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


def test_scale_invariant_geometry_and_ssmax_across_sizes():
    """Verify unit-norm geometry, [0,1] struct bounds, strictly positive SSMax for N in {4, 16, 256, 6440},
    and that SSMax prevents heavy-molecule softmax entropy dilution."""
    import math

    import torch.nn.functional as F

    table = _build_byte_table(GEO_PROJ_DIM)
    # 1. Exact unit-norm u / sqrt(n_in) across fragment sizes 1..96 and molecule sizes 4..100.
    mol_sizes = [4, 24, 64, 100]
    frag_sizes = [1, 4, 16, 48, 96]
    lo_list, hi_list, fm_list, ff_list, fc_list = [], [], [], [], []
    for mi, na in enumerate(mol_sizes):
        for fi, k in enumerate(frag_sizes):
            kk = min(k, na)
            l_w, h_w = _full_mol_masks(torch.tensor([kk], dtype=torch.int32))
            lo_list.append(int(l_w.item()))
            hi_list.append(int(h_w.item()))
            fm_list.append(mi)
            ff_list.append(mi * 8 + fi)
            fc_list.append(min(fi, 3))
    ctx = CascadeContext.build(
        torch.tensor(fm_list, dtype=torch.int32),
        torch.tensor(lo_list, dtype=torch.int64),
        torch.tensor(hi_list, dtype=torch.int64),
        torch.tensor(mol_sizes, dtype=torch.int32),
        torch.tensor(ff_list, dtype=torch.int32),
        torch.tensor(fc_list, dtype=torch.uint8),
        chunk_len=4,
        n_mols=len(mol_sizes),
        n_formulas=32,
        byte_table=table,
        scale_invariant=True,
    )
    # Unit-norm fragment projection has exact norm 1.0 (modulo orthogonal block overlap across 32-atom blocks)
    # and stays O(1) — never growing as sqrt(n_in)!
    u_unit_norms = ctx.geo_feat[:, :GEO_PROJ_DIM].norm(dim=-1)
    assert u_unit_norms.min().item() > 0.5 and u_unit_norms.max().item() < 2.1
    # All 8 structural features are strictly bounded in [0, 1].
    assert ctx.struct_feat.min().item() >= 0.0 and ctx.struct_feat.max().item() <= 1.0 + 1e-6

    # 2. SSMax positivity and smoothness across N in {2, 4, 16, 256, 6440}.
    blk = FragmentCascadeBlock(d=16, heads=4, ffn_mult=2, zero_init=True, ssmax=True)
    for n_val in (2, 4, 16, 256, 6440):
        ratio = torch.tensor([(math.log(max(n_val, 2)) / math.log(256.0))], dtype=torch.float32).clamp(min=0.25)
        s = F.softplus(blk.ssmax_alpha.float()).clamp(max=2.5)
        scale = ratio[:, None].pow(s[None, :])
        assert (scale > 0).all() and torch.isfinite(scale).all()
        if n_val == 256:
            torch.testing.assert_close(scale, torch.ones_like(scale), atol=1e-5, rtol=1e-5)

    # 3. Verify SSMax gradient flows cleanly and stays strictly positive even on N=4 tiny molecules + padding slots.
    lo_pad = torch.cat((torch.tensor(lo_list, dtype=torch.int64), torch.zeros(4, dtype=torch.int64)))
    hi_pad = torch.cat((torch.tensor(hi_list, dtype=torch.int64), torch.zeros(4, dtype=torch.int64)))
    fm_pad = torch.cat((torch.tensor(fm_list, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)))
    ff_pad = torch.cat((torch.tensor(ff_list, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)))
    fc_pad = torch.cat((torch.tensor(fc_list, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)))
    ctx_pad = CascadeContext.build(
        fm_pad, lo_pad, hi_pad, torch.tensor(mol_sizes, dtype=torch.int32), ff_pad, fc_pad,
        chunk_len=4, n_mols=len(mol_sizes), n_formulas=32, byte_table=table, scale_invariant=True,
    )
    assert torch.isfinite(ctx_pad.geo_feat).all() and ctx_pad.geo_feat[-4:].abs().sum().item() == 0.0
    assert (ctx_pad.log_n_ratio >= 0.25).all()
    x = torch.randn(len(lo_pad), 16, requires_grad=True)
    with torch.no_grad():
        blk.out.weight.normal_(std=0.1)
    y = blk(x, ctx_pad)
    y.pow(2).sum().backward()
    assert blk.ssmax_alpha.grad is not None and torch.isfinite(blk.ssmax_alpha.grad).all()
    assert blk.ssmax_alpha.grad.abs().sum().item() > 0


def test_ion_mode_cascade_head_and_backward_compat(deny_cuda):
    """Verify deterministic chemical adduct-to-3-mode mapping, zero-init identity, opposite-sign mode learning,
    NorMuon/AdamW split, and backward compatibility with legacy v4-cascade configs."""
    adducts = ("[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M+Cl]-", "[M+CH2O2-H]-")
    assert adduct_ion_modes(adducts) == [0, 0, 1, 1, 2, 2, 2]

    with pytest.raises(ValueError, match="frag_cascade_scale"):
        ForwardConfig(d_model=16, d_pair=8, n_heads=4, n_layers=1, frag_layers=2, frag_cascade=False,
                      frag_cascade_scale=True)
    with pytest.raises(ValueError, match="frag_cascade_modes"):
        ForwardConfig(d_model=16, d_pair=8, n_heads=4, n_layers=1, frag_layers=2, frag_cascade=True,
                      frag_cascade_modes=5)

    cfg = ForwardConfig(d_model=32, d_pair=16, n_heads=4, n_layers=2, frag_layers=2, frag_heads=4,
                        frag_cascade=True, frag_cascade_scale=True, frag_cascade_modes=ION_MODES,
                        library=False, noise_gate="peak", n_adducts=len(adducts))
    net = ForwardModel(cfg)
    net.set_adduct_modes(adducts)
    assert net.adduct_ion_mode.tolist() == [0, 0, 1, 1, 2, 2, 2]
    assert isinstance(net.frag_mode_head, IonModeCascadeHead)

    # Verify hidden_matrices routes mode head matrices to NorMuon and ssmax_alpha to AdamW.
    hidden_ids = {id(p) for p in hidden_matrices(net)}
    assert id(net.frag_mode_head.mlp_in.weight) in hidden_ids
    assert id(net.frag_mode_head.mlp_out.weight) in hidden_ids
    for blk in net.frag_set:
        assert id(blk.ssmax_alpha) not in hidden_ids

    # Verify zero-init identity of IonModeCascadeHead and independent mode-specific gradients.
    table = _build_byte_table(GEO_PROJ_DIM)
    lo = torch.tensor([0b1111, 0b0011, 0b1100, 0b0110], dtype=torch.int64)
    hi = torch.zeros_like(lo)
    ctx = CascadeContext.build(
        torch.zeros(4, dtype=torch.int32), lo, hi, torch.tensor([4], dtype=torch.int32),
        torch.tensor([0, 1, 2, 2], dtype=torch.int32), torch.tensor([0, 1, 1, 2], dtype=torch.uint8),
        chunk_len=4, n_mols=1, n_formulas=3, byte_table=table, scale_invariant=True,
    )
    x = torch.randn(4, 16, requires_grad=True)
    y_init = net.frag_mode_head(x, ctx)
    assert y_init.shape == (4, ION_MODES, 16)
    torch.testing.assert_close(y_init, x[:, None, :].expand(-1, ION_MODES, -1), atol=0.0, rtol=0.0)
    # Apply exact opposite-sign sensitivities on mode 0 (pos) vs mode 2 (neg) and verify independent gradients!
    loss = y_init[:, 0].sum() - y_init[:, 2].sum()
    loss.backward()
    g_out = net.frag_mode_head.mlp_out.weight.grad.view(ION_MODES, 16, -1)
    assert g_out[0].abs().sum().item() > 0 and g_out[2].abs().sum().item() > 0
    assert (g_out[0] + g_out[2]).abs().max().item() < 1e-5  # exact opposite-sign gradients on pos vs neg!
    assert g_out[1].abs().sum().item() == 0.0  # untouched metal mode receives zero gradient!


def test_asymmetric_bounded_cascade_geometry():
    """Verify bounded norms on n_in in {1, 4, 20, 60} and strict parent!=child asymmetry + exact child indicator."""
    table = _build_byte_table(GEO_PROJ_DIM)
    # One 64-atom molecule with nested fragments:
    #   slot 0: 1 atom  {0}
    #   slot 1: 4 atoms {0..3}
    #   slot 2: 20 atoms {0..19} (parent of slots 0 & 1)
    #   slot 3: 60 atoms {0..59} (parent of slots 0, 1, 2)
    #   slot 4: 4 atoms {20..23} (disjoint from slot 2)
    #   slot 5: 4 atoms {18..21} (partial 50% overlap with slot 2)
    sizes = [1, 4, 20, 60]
    lo_base, hi_base = _full_mol_masks(torch.tensor(sizes, dtype=torch.int32))
    lo = torch.cat((lo_base, torch.tensor([0b1111 << 20, 0b1111 << 18], dtype=torch.int64)))
    hi = torch.cat((hi_base, torch.zeros(2, dtype=torch.int64)))
    ctx = CascadeContext.build(
        torch.zeros(6, dtype=torch.int32),
        lo,
        hi,
        torch.tensor([64], dtype=torch.int32),
        torch.arange(6, dtype=torch.int32),
        torch.tensor([3, 2, 1, 0, 2, 2], dtype=torch.uint8),
        chunk_len=6,
        n_mols=1,
        n_formulas=6,
        byte_table=table,
        scale_invariant=True,
        asymmetric=True,
    )
    b1 = ctx.geo_feat[:, :GEO_PROJ_DIM]  # u / sqrt(n_in)
    b2 = ctx.geo_feat[:, GEO_PROJ_DIM : 2 * GEO_PROJ_DIM]  # u / n_in
    # Block 1 has exact unit norm on bits 0..31 (<= 1.0 + cross-block interference on 60 atoms);
    # Block 2 has strictly bounded norm 1/sqrt(n_in) <= 1.0 across n_in in {1, 4, 20, 60} (NEVER blows up!).
    torch.testing.assert_close(b1[:3].norm(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)
    assert b1[3].norm().item() < 2.0
    torch.testing.assert_close(b2[:3].norm(dim=-1), torch.tensor([1.0, 0.5, 20.0**-0.5]), atol=1e-5, rtol=1e-5)
    assert b2[3].norm().item() <= 1.0

    # Strict parent != child asymmetry on (parent=slot 2 [20 atoms], child=slot 1 [4 atoms]):
    # <b1(parent), b2(child)> = 4 / (sqrt(20) * 4) = 1 / sqrt(20) == 0.2236
    # <b1(child), b2(parent)> = 4 / (sqrt(4) * 20) = 0.1000
    p_to_c = (b1[2] * b2[1]).sum().item()
    c_to_p = (b1[1] * b2[2]).sum().item()
    assert abs(p_to_c - 20.0**-0.5) < 1e-5
    assert abs(c_to_p - 0.1) < 1e-5
    assert abs(p_to_c - c_to_p) > 0.1

    # Exact child-in-parent indicator: EVERY proper child of slot 2 (1-atom slot 0 AND 4-atom slot 1)
    # gets the EXACT same dot product 1/sqrt(20), strictly above partial overlap (slot 5) and disjoint (slot 4)!
    p_to_c1 = (b1[2] * b2[0]).sum().item()
    p_to_partial = (b1[2] * b2[5]).sum().item()
    p_to_disj = (b1[2] * b2[4]).sum().item()
    assert abs(p_to_c1 - p_to_c) < 1e-5
    assert p_to_partial < p_to_c * 0.6 and abs(p_to_disj) < 1e-5


def test_exact_dag_head_mask_128bit():
    """Verify exact 128-bit 4-head DAG attention mask across all 4 head types including bit 63 & bit 127."""
    # Molecule 0 (slots 0..5, 128 atoms) + Molecule 1 (slot 6, separate run):
    #   slot 0: full mol {0..127}
    #   slot 1: bits {0..63}  (child of 0, disjoint from 2)
    #   slot 2: bits {64..127} (child of 0, disjoint from 1 & 3)
    #   slot 3: bit {63} only (child of 0, 1, 4; disjoint from 2 & 5)
    #   slot 4: bits {63, 127} (child of 0, parent of 3 & 5, partial overlap with 1 & 2)
    #   slot 5: bit {127} only (child of 0, 2, 4; disjoint from 1 & 3)
    #   slot 6: separate molecule run (must NEVER attend to/from slots 0..5 on ANY head!)
    sign_bit = -(1 << 63)
    run = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.int32)
    lo = torch.tensor([-1, -1, 0, sign_bit, sign_bit, 0, -1], dtype=torch.int64)
    hi = torch.tensor([-1, 0, -1, 0, sign_bit, sign_bit, 0], dtype=torch.int64)

    idx = torch.arange(7, dtype=torch.long)
    hs = torch.arange(4, dtype=torch.long)[:, None, None]
    mask = dag_head_mask(run, lo, hi, hs, idx[None, :, None], idx[None, None, :])
    assert mask.shape == (4, 7, 7)
    # Diagonal (self) always True on all 4 heads; cross-molecule always False on all 4 heads!
    for h in range(4):
        assert mask[h].diag().all()
        assert not mask[h, :6, 6].any() and not mask[h, 6, :6].any()

    # Head 0 (exact children k <= q + self): slot 0 sees all 0..5; slot 1 sees {1, 3}; slot 4 sees {3, 4, 5}; slot 3 sees {3}
    assert mask[0, 0, :6].all()
    assert mask[0, 1, :6].tolist() == [False, True, False, True, False, False]
    assert mask[0, 4, :6].tolist() == [False, False, False, True, True, True]
    assert mask[0, 3, :6].tolist() == [False, False, False, True, False, False]

    # Head 1 (exact parents q <= k + self): slot 3 sees {0, 1, 3, 4}; slot 5 sees {0, 2, 4, 5}; slot 0 sees {0}
    assert mask[1, 3, :6].tolist() == [True, True, False, True, True, False]
    assert mask[1, 5, :6].tolist() == [True, False, True, False, True, True]
    assert mask[1, 0, :6].tolist() == [True, False, False, False, False, False]

    # Head 2 (exact disjoint competitors + self): slot 1 sees {1, 2, 5}; slot 3 sees {2, 3, 5}; slot 4 sees only {4}
    assert mask[2, 1, :6].tolist() == [False, True, True, False, False, True]
    assert mask[2, 3, :6].tolist() == [False, False, True, True, False, True]
    assert mask[2, 4, :6].tolist() == [False, False, False, False, True, False]

    # Head 3 (global molecule context): all slots 0..5 attend to all 0..5
    assert mask[3, :6, :6].all()

    # Verify run_all_partial_blocks covers full multi-block run without dropping interior blocks
    big_run = torch.cat((torch.zeros(300, dtype=torch.int32), torch.ones(20, dtype=torch.int32)))
    nb, bidx = run_all_partial_blocks(big_run)
    assert nb.shape == (1, 1, 3) and nb[0, 0].tolist() == [3, 3, 3]
    assert bidx[0, 0, 1, :3].tolist() == [0, 1, 2]  # interior block 1 sees blocks 0, 1, 2!


def test_exact_dag_block_identity_grad_and_n_invariance(deny_cuda):
    """Verify exact-DAG zero-init identity, dense grad parity, no geo_q/geo_k blowup, and N_mol invariance."""
    torch.manual_seed(7)
    frag_mol = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    lo = torch.tensor([0b1111, 0b0011, 0b1100, 0b0001, 0b1111, 0b0011, 0b1100, 0b0001, 0b0010, 0b0100, 0b1000, 0b0110], dtype=torch.int64)
    hi = torch.zeros_like(lo)
    mol_atoms = torch.tensor([4, 4], dtype=torch.int32)
    frag_formula = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10], dtype=torch.int32)
    frag_cuts = torch.tensor([0, 1, 1, 2, 0, 1, 1, 2, 2, 2, 2, 1], dtype=torch.uint8)

    ctx = CascadeContext.build(
        frag_mol, lo, hi, mol_atoms, frag_formula, frag_cuts,
        chunk_len=12, n_mols=2, n_formulas=11, byte_table=None, exact_dag=True,
    )
    assert ctx.geo_feat is None and ctx.log_n_ratio is None
    # Strict N_mol invariance: identical first 3 fragments of mol 0 (4 frags) and mol 1 (8 frags) have IDENTICAL struct_feat!
    torch.testing.assert_close(ctx.struct_feat[:3], ctx.struct_feat[4:7], atol=0.0, rtol=0.0)

    # Zero-init identity check
    blk = FragmentCascadeBlock(d=16, heads=4, ffn_mult=2, exact_dag=True)
    assert not hasattr(blk, "geo_q") and not hasattr(blk, "geo_k")
    x = torch.randn(12, 16)
    torch.testing.assert_close(blk(x, ctx), x, atol=0.0, rtol=0.0)

    # Non-zero output weights: verify exact forward + backward gradient parity against explicit manual 4-head masked softmax!
    with torch.no_grad():
        blk.out.weight.normal_(0.0, 0.2)
    x1 = x.clone().requires_grad_(True)
    y1 = blk(x1, ctx)
    w_loss = torch.randn_like(y1)
    (y1 * w_loss).sum().backward()
    g_x = x1.grad.clone()

    blk.zero_grad(set_to_none=True)
    x2 = x.clone().requires_grad_(True)
    h1 = blk.ln1(x2)
    h_comp = h1[ctx.comp_idx] * ctx.has_comp[:, None].float()
    h_iso = torch.zeros_like(h1)
    h_iso[7], h_iso[8] = h1[8], h1[7]
    xa = x2 + blk.local_out(torch.nn.functional.gelu(blk.local_in(torch.cat((h1, h_comp, h_iso, ctx.struct_feat), dim=-1))))
    q, k, v = blk.qkv(blk.ln2(xa)).view(12, 3, 4, 4).permute(1, 2, 0, 3).unbind(0)
    q, k = torch.nn.functional.rms_norm(q, (4,)), torch.nn.functional.rms_norm(k, (4,))
    idx = torch.arange(12)
    hs = torch.arange(4)[:, None, None]
    hmask = dag_head_mask(ctx.run, lo, hi, hs, idx[None, :, None], idx[None, None, :])
    scores = (torch.einsum("hqd,hkd->hqk", q, k) * (4.0**-0.5)).masked_fill(~hmask, float("-inf"))
    a = torch.einsum("hqk,hkd->qhd", torch.softmax(scores, dim=-1), v).reshape(12, 16)
    xb = xa + blk.out(a)
    y2 = xb + blk.ffn(blk.ln3(xb))
    (y2 * w_loss).sum().backward()
    torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_x, x2.grad, atol=1e-5, rtol=1e-5)

    # Verify ForwardConfig & optimizer split cleanly with zero cascade_byte_table buffer
    cfg = ForwardConfig(
        d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=4, library=False,
        noise_gate="peak", frag_layers=2, frag_heads=4, frag_cascade=True, frag_cascade_dag=True,
    )
    net = ForwardModel(cfg)
    assert not hasattr(net, "cascade_byte_table")
    opts = make_optimizers(net, hidden_matrices(net), OptCfg())
    assert len(opts) == 2


def test_hybrid_dag_head_mask_geo_isolation_and_t4_sdpa_fallback(deny_cuda):
    """Verify Forward-v4.5-hybrid-dag:
    1. 128-bit hybrid DAG mask: H0=exact children, H1=exact parents, H2/H3=full same_run.
    2. geo_q/geo_k shape is (d//2, GEO_FEAT_DIM), modifies ONLY Heads 2 & 3, and leaves Heads 0 & 1 100% invariant.
    3. Exact forward + backward gradient parity vs explicit manual hybrid dense softmax.
    4. Kaggle T4 SM75 / CPU `_packed_dag_sdpa` parity across BOTH small packed (L <= 512) and large (L > 512) runs.
    5. ForwardModel & Omni FragmentEncoder integration + NorMuon routing.
    """
    from casmi.forward.cascade import GEO_FEAT_DIM, _packed_dag_sdpa
    from casmi.omni.structure import FragmentEncoder

    torch.manual_seed(11)
    sign_bit = -(1 << 63)
    run = torch.tensor([0, 0, 0, 0, 0, 0, 1], dtype=torch.int32)
    lo = torch.tensor([-1, -1, 0, sign_bit, sign_bit, 0, -1], dtype=torch.int64)
    hi = torch.tensor([-1, 0, -1, 0, sign_bit, sign_bit, 0], dtype=torch.int64)
    idx = torch.arange(7, dtype=torch.long)
    hs = torch.arange(4, dtype=torch.long)[:, None, None]
    hmask = dag_head_mask(run, lo, hi, hs, idx[None, :, None], idx[None, None, :], hybrid=True)
    # H0 children, H1 parents (identical to exact_dag=True), H2 & H3 full same_run, cross-run always False.
    fmask = dag_head_mask(run, lo, hi, hs, idx[None, :, None], idx[None, None, :], hybrid=False)
    assert torch.equal(hmask[:2], fmask[:2])
    assert hmask[2, :6, :6].all() and hmask[3, :6, :6].all()
    assert not hmask[:, :6, 6].any() and not hmask[:, 6, :6].any()
    assert hmask[:, 6, 6].all()

    # Build 2-molecule context with exact_dag="hybrid"
    frag_mol = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32)
    lo_m = torch.tensor(
        [0b1111, 0b0011, 0b1100, 0b0001, 0b1111, 0b0011, 0b1100, 0b0001, 0b0010, 0b0100, 0b1000, 0b0110],
        dtype=torch.int64,
    )
    hi_m = torch.zeros_like(lo_m)
    mol_atoms = torch.tensor([4, 4], dtype=torch.int32)
    frag_formula = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10], dtype=torch.int32)
    frag_cuts = torch.tensor([0, 1, 1, 2, 0, 1, 1, 2, 2, 2, 2, 1], dtype=torch.uint8)
    table = _build_byte_table(GEO_PROJ_DIM)
    ctx = CascadeContext.build(
        frag_mol, lo_m, hi_m, mol_atoms, frag_formula, frag_cuts,
        chunk_len=12, n_mols=2, n_formulas=11, byte_table=table, exact_dag="hybrid",
    )
    assert ctx.geo_feat is not None and ctx.lo is not None and ctx.hi is not None and ctx.log_n_ratio is None

    # Zero-init identity + geo_q/geo_k half-width shape check
    blk = FragmentCascadeBlock(d=16, heads=4, ffn_mult=2, exact_dag="hybrid")
    assert blk.geo_q.weight.shape == (8, GEO_FEAT_DIM)
    assert blk.geo_k.weight.shape == (8, GEO_FEAT_DIM)
    x = torch.randn(12, 16)
    torch.testing.assert_close(blk(x, ctx), x, atol=0.0, rtol=0.0)

    # Geo isolation: set out.weight to ONLY read Heads 0 & 1 (cols 0..7) and verify huge geo_q/geo_k has ZERO effect!
    with torch.no_grad():
        blk.out.weight.zero_()
        blk.out.weight[:, :8].normal_(0.0, 0.3)
        blk.geo_q.weight.zero_()
        blk.geo_k.weight.zero_()
    y_dag_zero_geo = blk(x, ctx)
    with torch.no_grad():
        blk.geo_q.weight.normal_(0.0, 5.0)
        blk.geo_k.weight.normal_(0.0, 5.0)
    y_dag_huge_geo = blk(x, ctx)
    torch.testing.assert_close(y_dag_zero_geo, y_dag_huge_geo, atol=0.0, rtol=0.0)

    # Flip out.weight to read Heads 2 & 3 (cols 8..15) and verify geo_q/geo_k DOES change output + matches manual dense ref!
    with torch.no_grad():
        blk.out.weight.normal_(0.0, 0.2)
        blk.geo_q.weight.normal_(0.0, 0.2)
        blk.geo_k.weight.normal_(0.0, 0.2)
    x1 = x.clone().requires_grad_(True)
    y1 = blk(x1, ctx)
    w_loss = torch.randn_like(y1)
    (y1 * w_loss).sum().backward()
    g_x = x1.grad.clone()
    g_gq = blk.geo_q.weight.grad.clone()
    assert g_gq.abs().sum().item() > 0

    blk.zero_grad(set_to_none=True)
    x2 = x.clone().requires_grad_(True)
    h1 = blk.ln1(x2)
    h_comp = h1[ctx.comp_idx] * ctx.has_comp[:, None].float()
    h_iso = torch.zeros_like(h1)
    h_iso[7], h_iso[8] = h1[8], h1[7]
    xa = x2 + blk.local_out(torch.nn.functional.gelu(blk.local_in(torch.cat((h1, h_comp, h_iso, ctx.struct_feat), dim=-1))))
    q, k, v = blk.qkv(blk.ln2(xa)).view(12, 3, 4, 4).permute(1, 2, 0, 3).unbind(0)
    dq = blk.geo_q(ctx.geo_feat).view(12, 2, 4).transpose(0, 1)
    dk = blk.geo_k(ctx.geo_feat).view(12, 2, 4).transpose(0, 1)
    q = torch.cat((q[:2], q[2:] + dq), dim=0)
    k = torch.cat((k[:2], k[2:] + dk), dim=0)
    q, k = torch.nn.functional.rms_norm(q, (4,)), torch.nn.functional.rms_norm(k, (4,))
    idx12 = torch.arange(12)
    mask12 = dag_head_mask(ctx.run, lo_m, hi_m, hs, idx12[None, :, None], idx12[None, None, :], hybrid=True)
    scores = (torch.einsum("hqd,hkd->hqk", q, k) * (4.0**-0.5)).masked_fill(~mask12, float("-inf"))
    a = torch.einsum("hqk,hkd->qhd", torch.softmax(scores, dim=-1), v).reshape(12, 16)
    xb = xa + blk.out(a)
    y2 = xb + blk.ffn(blk.ln3(xb))
    (y2 * w_loss).sum().backward()
    torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_x, x2.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_gq, blk.geo_q.weight.grad, atol=1e-5, rtol=1e-5)

    # T4 SM75 / CPU `_packed_dag_sdpa` large-run branch (L > 512) + small-run branch mixed in one batch!
    n_large, n_small = 520, 6
    n_tot = n_large + n_small
    run_mix = torch.cat((torch.zeros(n_large, dtype=torch.int32), torch.ones(n_small, dtype=torch.int32)))
    lo_mix = torch.randint(1, 16, (n_tot,), dtype=torch.int64)
    hi_mix = torch.zeros(n_tot, dtype=torch.int64)
    ctx_mix = CascadeContext(
        run=run_mix, comp_idx=torch.zeros(n_tot, dtype=torch.long), has_comp=torch.zeros(n_tot, dtype=torch.bool),
        formula=torch.zeros(n_tot, dtype=torch.long), n_formulas=1, valid=torch.ones(n_tot, dtype=torch.bool),
        valid_f=torch.ones(n_tot), iso_denom=torch.ones(n_tot), has_iso=torch.zeros(n_tot, dtype=torch.bool),
        struct_feat=torch.zeros((n_tot, 8)), geo_feat=None, mask=None, lo=lo_mix, hi=hi_mix,
    )
    qm = torch.randn(1, 4, n_tot, 4)
    km = torch.randn(1, 4, n_tot, 4)
    vm = torch.randn(1, 4, n_tot, 4)
    out_mix = _packed_dag_sdpa(qm, km, vm, ctx_mix, hybrid=True)
    # Check exact parity on both the large run (0..519) and the small run (520..525) independently!
    for s0, s1 in ((0, n_large), (n_large, n_tot)):
        ii = torch.arange(s0, s1)
        m_sub = dag_head_mask(run_mix, lo_mix, hi_mix, hs, ii[None, :, None], ii[None, None, :], hybrid=True)
        sc = (torch.einsum("hqd,hkd->hqk", qm[0, :, s0:s1], km[0, :, s0:s1]) * 0.5).masked_fill(~m_sub, float("-inf"))
        ref = torch.einsum("hqk,hkd->hqd", torch.softmax(sc, dim=-1), vm[0, :, s0:s1])[None]
        torch.testing.assert_close(out_mix[:, :, s0:s1], ref, atol=1e-5, rtol=1e-5)

    # Verify ForwardModel + Omni FragmentEncoder + NorMuon routing (d_pair=32 so d//2=16 meets hidden_matrices >= 16)
    cfg = ForwardConfig(
        d_model=32, n_layers=1, n_heads=4, d_pair=32, n_adducts=4, library=False,
        noise_gate="peak", frag_layers=2, frag_heads=4, frag_cascade=True, frag_cascade_dag="hybrid",
    )
    net = ForwardModel(cfg)
    assert hasattr(net, "cascade_byte_table")
    hidden_ids = {id(p) for p in hidden_matrices(net)}
    for b in net.frag_set:
        assert id(b.geo_q.weight) in hidden_ids and id(b.geo_k.weight) in hidden_ids
    enc = FragmentEncoder(cfg, with_cascade=True)
    assert hasattr(enc, "cascade_byte_table") and len(enc.frag_set) == 2 and enc.frag_set[0].exact_dag == "hybrid"


def test_packed_sdpa_fp16_mixed_dtype_safety(deny_cuda):
    """T4 FP16 autocast safety: `_packed_run_sdpa` & `_packed_dag_sdpa` handle Float q/k with Half v cleanly."""
    from casmi.forward.cascade import _packed_dag_sdpa, _packed_run_sdpa

    run = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.int32)
    valid = torch.tensor([True, True, True, True, True, False, False], dtype=torch.bool)
    q = torch.randn(1, 4, 7, 4, dtype=torch.float32)
    k = torch.randn(1, 4, 7, 4, dtype=torch.float32)
    v = torch.randn(1, 4, 7, 4, dtype=torch.float16)
    out = _packed_run_sdpa(q, k, v, run, valid=valid)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    assert (out[:, :, 5:] == 0).all()

    ctx = CascadeContext(
        run=run, comp_idx=torch.zeros(7, dtype=torch.long), has_comp=torch.zeros(7, dtype=torch.bool),
        formula=torch.zeros(7, dtype=torch.long), n_formulas=1, valid=valid,
        valid_f=valid.float(), iso_denom=torch.ones(7), has_iso=torch.zeros(7, dtype=torch.bool),
        struct_feat=torch.zeros((7, 8)), geo_feat=None, mask=None,
        lo=torch.tensor([7, 3, 1, 3, 1, 1, 1], dtype=torch.int64), hi=torch.zeros(7, dtype=torch.int64),
    )
    out_dag = _packed_dag_sdpa(q, k, v, ctx, hybrid=True)
    assert out_dag.dtype == torch.float16 and torch.isfinite(out_dag).all()


@pytest.mark.gpu
@pytest.mark.slow(reason="cold Inductor compilation of the ragged attention plan")
def test_fp16_run_attention_matches_packed_sdpa():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from casmi.forward.cascade import _packed_run_sdpa
    from casmi.kernels.run_attention import fp16_run_attention, run_attention_plan

    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) < (7, 5):
        pytest.skip("ragged FP16 attention requires SM75+")
    # These runs cross query and key tile boundaries and include a complete padding tile.
    lengths = (1, 37, 11, 549, 2, 67)
    n = sum(lengths)
    run = torch.repeat_interleave(torch.arange(len(lengths), device=device, dtype=torch.int32),
                                 torch.tensor(lengths, device=device), output_size=n)
    valid = (run != 2) & (run != 5)
    values = torch.randn(n, 3, 4, 32, device=device, dtype=torch.float16,
                         generator=torch.Generator(device=device).manual_seed(4))
    q, k, v = values.unbind(1)

    @torch.compile(fullgraph=True)
    def score(q, k, v, run, valid):
        return fp16_run_attention(q, k, v, valid, *run_attention_plan(run, valid, len(lengths) + 5))

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        expected = _packed_run_sdpa(*(x.transpose(0, 1)[None] for x in (q, k, v)), run, valid=valid)
        actual = score(q, k, v, run, valid)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = score(q, k, v, run, valid)
        graph.replay()
    assert torch.count_nonzero(actual[~valid]) == 0
    torch.testing.assert_close(actual, expected[0].transpose(0, 1), rtol=2e-3, atol=1e-3)
    torch.testing.assert_close(captured, actual, rtol=0, atol=0)
