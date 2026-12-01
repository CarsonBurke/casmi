"""Fast unit tests for Stage1-Unified v1 (multi-query attention pooling + ColBERT late interaction)."""

from __future__ import annotations

import ast
import inspect

import torch

from casmi.stage1_unified.model import (
    ADDUCT_MASS_SHIFT,
    CORPUS_ADDUCT_ORDER,
    Stage1UnifiedConfig,
    Stage1UnifiedModel,
    compute_stage1_unified_loss,
    score_scans_against_mols,
)


def _tiny_cfg() -> Stage1UnifiedConfig:
    return Stage1UnifiedConfig(
        d_spec=32,
        spec_layers=2,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        n_adducts=32,
        n_spec_slots=4,
        p_max=12,
        d_mol=32,
        mol_layers=2,
        mol_heads=4,
        mol_ffn_mult=2,
        mol_hidden=64,
        n_mol_slots=4,
        d_sub=16,
        fp_bit_dropout=0.1,
        dropout=0.0,
    )


def _dummy_scans(B: int = 8, P: int = 12):
    torch.manual_seed(0)
    mz = torch.rand(B, P, dtype=torch.float64) * 400.0 + 50.0
    w = torch.rand(B, P, dtype=torch.float32)
    w = w / w.sum(dim=-1, keepdim=True)
    valid = torch.ones(B, P, dtype=torch.bool)
    valid[:, -2:] = False
    pmz = torch.linspace(200.0, 600.0, B, dtype=torch.float64)
    adduct = torch.tensor([6, 9, 19, 6, 9, 19, 6, 8][:B], dtype=torch.long)
    polarity = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1][:B], dtype=torch.long)
    ce = torch.full((B, 6), float("nan"), dtype=torch.float32)
    ce[0, 0] = 20.0
    ce[1, :3] = torch.tensor([10.0, 20.0, 40.0])  # stepped CE
    energy = torch.rand(B, 4, dtype=torch.float32)
    return mz, w, valid, pmz, adduct, polarity, ce, energy


def test_adduct_mass_shift_table_complete_and_finite():
    assert len(CORPUS_ADDUCT_ORDER) == 22
    for nm in CORPUS_ADDUCT_ORDER:
        assert nm in ADDUCT_MASS_SHIFT
        assert abs(ADDUCT_MASS_SHIFT[nm]) < 150.0
    assert abs(ADDUCT_MASS_SHIFT["[M+H]+"] - 1.007276) < 1e-5
    assert abs(ADDUCT_MASS_SHIFT["[M+Na]+"] - 22.989221) < 1e-5
    assert abs(ADDUCT_MASS_SHIFT["[M-H]-"] + 1.007276) < 1e-5


def test_spectrum_encoder_shapes_and_ce_nan_safety():
    cfg = _tiny_cfg()
    model = Stage1UnifiedModel(cfg).eval()
    mz, w, valid, pmz, adduct, polarity, ce, energy = _dummy_scans(B=8, P=cfg.p_max)

    z = model.encode_spec(mz, w, valid, pmz, adduct, polarity, ce, energy)
    assert z.shape == (8, cfg.n_spec_slots, cfg.d_sub)
    assert torch.isfinite(z).all()
    norms = z.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    ce_all_nan = torch.full_like(ce, float("nan"))
    model.train()
    z_nan = model.encode_spec(mz, w, valid, pmz, adduct, polarity, ce_all_nan, energy)
    assert torch.isfinite(z_nan).all()
    z_nan.sum().backward()
    for p in model.spec.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_molecule_pma_pool_shapes_and_gradients():
    cfg = _tiny_cfg()
    model = Stage1UnifiedModel(cfg)
    # Minimal synthetic packed graph with 3 molecules in 2 rows of len 10
    M_cap = 4  # 3 real mols + 1 dummy (slot 3)
    R, L = 2, 10
    x_flat = torch.randn(R * L, cfg.d_mol, requires_grad=True)
    g_full = torch.randn(M_cap, cfg.d_mol, requires_grad=True)
    g_kind = torch.zeros((R, L), dtype=torch.long)
    g_mol = torch.full((R, L), M_cap - 1, dtype=torch.long)
    # mol 0: tokens 0..3 in row 0; mol 1: tokens 4..7 in row 0; mol 2: tokens 0..4 in row 1
    g_kind[0, 0] = 1; g_kind[0, 1:4] = 2; g_mol[0, 0:4] = 0
    g_kind[0, 4] = 1; g_kind[0, 5:8] = 2; g_mol[0, 4:8] = 1
    g_kind[1, 0] = 1; g_kind[1, 1:5] = 2; g_mol[1, 0:5] = 2

    out = model.mol_pma(x_flat, g_full, g_kind, g_mol)
    assert out.shape == (M_cap, cfg.n_mol_slots, cfg.d_sub)
    assert torch.isfinite(out).all()
    out[:3].sum().backward()
    assert x_flat.grad is not None and torch.isfinite(x_flat.grad).all()
    # Padding tokens must receive zero gradient
    assert (x_flat.grad[8:10] == 0).all()
    assert (x_flat.grad[15:20] == 0).all()


def test_neutral_mass_and_adduct_sensitivity():
    cfg = _tiny_cfg()
    model = Stage1UnifiedModel(cfg).eval()
    mz, w, valid, pmz, adduct, polarity, ce, energy = _dummy_scans(B=2, P=cfg.p_max)
    adduct_h = torch.tensor([6, 6], dtype=torch.long)
    adduct_na = torch.tensor([9, 9], dtype=torch.long)
    z_h = model.encode_spec(mz, w, valid, pmz, adduct_h, polarity, ce, energy)
    z_na = model.encode_spec(mz, w, valid, pmz, adduct_na, polarity, ce, energy)
    assert not torch.allclose(z_h, z_na, atol=1e-3)


def test_multi_scan_colbert_complementary_aggregation():
    # Scan 0 matches mol slot 0 ([1, 0]); Scan 1 matches mol slot 1 ([0, 1]).
    # Mol 0 has both slots ([1,0] and [0,1]); Mol 1 only has [1,0] twice.
    # Complementary ColBERT must rank Mol 0 strictly above Mol 1!
    z_scans = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]], dtype=torch.float32)  # (S=2, Q=2, D=2)
    z_mols = torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32)   # (N=2, M=2, D=2)
    s_cb = score_scans_against_mols(z_scans, z_mols, tau=10.0, agg="colbert")
    s_max = score_scans_against_mols(z_scans, z_mols, tau=10.0, agg="max")
    assert s_cb.shape == (2,)
    assert s_cb[0] > s_cb[1]  # Complementary scans favor Mol 0!
    assert torch.isfinite(s_max).all()


def test_swapguard_colbert_loss_gradients_and_sync_free_path():
    torch.manual_seed(42)
    B, K, N, Q, M, D = 8, 4, 24, 4, 4, 16
    z_spec = torch.randn(B, Q, D, requires_grad=True)
    z_mol = torch.randn(N, M, D, requires_grad=True)
    zs = torch.nn.functional.normalize(z_spec, dim=-1)
    zm = torch.nn.functional.normalize(z_mol, dim=-1)

    cand_slot = torch.zeros(B, 1 + K, dtype=torch.long)
    cand_slot[:, 0] = torch.arange(B)
    for b in range(B):
        cand_slot[b, 1:] = torch.arange(B + b * 2, B + b * 2 + K) % N
    cand_valid = torch.ones(B, 1 + K, dtype=torch.bool)
    mol_hash = torch.arange(100, 100 + N, dtype=torch.long)
    truth_hash = mol_hash[:B]
    cand_hash = mol_hash[cand_slot]
    polarity = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    tau = torch.tensor(16.0)

    loss, metrics = compute_stage1_unified_loss(
        zs, zm, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, tau, return_metrics=True
    )
    assert torch.isfinite(loss)
    assert "l_swap_corr" in metrics and "swap_rho" in metrics and "l_div" in metrics
    loss.backward()
    assert z_spec.grad is not None and torch.isfinite(z_spec.grad).all()
    assert z_mol.grad is not None and torch.isfinite(z_mol.grad).all()

    loss2, m2 = compute_stage1_unified_loss(
        zs.detach(), zm.detach(), cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, tau, return_metrics=False
    )
    assert m2 == {}
    assert torch.allclose(loss.detach(), loss2, atol=1e-5)


def test_no_pc_sids_no_domain_no_lib_in_model():
    import casmi.stage1_unified.model as mod

    tree = ast.parse(inspect.getsource(mod))
    names = (
        {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        | {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    )
    for banned in ("pc_sids", "domain_id", "lib_id", "in_coconut", "in_lotus", "pc_literature"):
        assert banned not in names, f"Banned feature/shortcut '{banned}' referenced in Stage1UnifiedModel!"
