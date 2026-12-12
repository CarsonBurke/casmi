"""Fast unit tests for Stage1-Unified v1 (multi-query attention pooling + ColBERT late interaction)."""

from __future__ import annotations

import ast
import inspect

import numpy as np
import torch
import torch.nn.functional as F

from casmi.stage1_unified.data import build_corpus_negatives, compute_minor_adduct_sampling_weights
from casmi.stage1_unified.model import (
    ADDUCT_MASS_SHIFT,
    CORPUS_ADDUCT_ORDER,
    Stage1UnifiedConfig,
    Stage1UnifiedModel,
    compute_stage1_unified_loss,
    extract_mol_formula_features,
    score_scans_against_mols,
    slot_offdiag_abs_cos,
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
    import casmi.stage1_unified.data as data_mod
    import casmi.stage1_unified.model as mod

    for m in (mod, data_mod):
        tree = ast.parse(inspect.getsource(m))
        names = (
            {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            | {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
            | {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
        )
        for banned in ("pc_sids", "domain_id", "lib_id", "in_coconut", "in_lotus", "pc_literature"):
            assert banned not in names, f"Banned feature/shortcut '{banned}' referenced in {m.__name__}!"


def test_pma_and_spectrum_slots_non_collapsed():
    """Verify orthogonal slot init + independent per-slot projections prevent v1/v2 slot collapse."""
    torch.manual_seed(7)
    cfg = Stage1UnifiedConfig(
        d_spec=128,
        spec_layers=2,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=16,
        n_adducts=32,
        n_spec_slots=4,
        p_max=12,
        d_mol=128,
        mol_layers=2,
        mol_heads=4,
        mol_ffn_mult=2,
        mol_hidden=256,
        n_mol_slots=4,
        d_sub=128,
        fp_bit_dropout=0.1,
        dropout=0.0,
    )
    model = Stage1UnifiedModel(cfg).eval()

    # 1. Orthogonal PMA queries
    q_norm = F.normalize(model.mol_pma.queries, dim=-1)
    q_gram = (q_norm @ q_norm.T) - torch.eye(cfg.n_mol_slots)
    assert q_gram.abs().max().item() < 1e-4

    # 2. Spectrum slot non-collapse
    mz, w, valid, pmz, adduct, polarity, ce, energy = _dummy_scans(B=8, P=cfg.p_max)
    z_spec = model.encode_spec(mz, w, valid, pmz, adduct, polarity, ce, energy)
    spec_cos = float(slot_offdiag_abs_cos(z_spec).item())
    assert spec_cos < 0.35, f"Spectrum slots collapsed at init: off-diag |cos|={spec_cos:.4f}"

    # 3. Molecule PMA slot non-collapse (even with identical atom states across a molecule)
    M_cap, R, L = 8, 2, 16
    x_flat = torch.randn(R * L, cfg.d_mol)
    g_full = torch.randn(M_cap, cfg.d_mol)
    g_kind = torch.zeros((R, L), dtype=torch.long)
    g_mol = torch.full((R, L), M_cap - 1, dtype=torch.long)
    for m_i in range(6):
        r = m_i // 3
        c0 = (m_i % 3) * 5
        g_kind[r, c0] = 1
        g_kind[r, c0 + 1 : c0 + 5] = 2
        g_mol[r, c0 : c0 + 5] = m_i
    raw_mol = model.mol_pma(x_flat, g_full, g_kind, g_mol)[:6]
    z_mol = F.normalize(raw_mol, dim=-1)
    mol_cos = float(slot_offdiag_abs_cos(z_mol).item())
    assert mol_cos < 0.35, f"Molecule PMA slots collapsed at init: off-diag |cos|={mol_cos:.4f}"


def test_build_corpus_negatives_v4_clean_and_mass_prioritized(tmp_path):
    """Verify corpus-vs-corpus hard negatives strictly respect active clean owners, zero self-collisions, and 15-ppm priority."""
    # 6 owners:
    #   0, 1, 2: exact same neutral mass 300.1000 (isomers, active)
    #   3: neutral mass 300.1020 (~6.7 ppm from 300.1000, active)
    #   4: neutral mass 300.1000 BUT owner_weight=0 (excluded/uncached -> MUST NEVER appear as negative!)
    #   5: neutral mass 300.2500 (~500 ppm -> fallback, active)
    #   6: neutral mass 500.0000 (far mass, active -> must NOT appear for 300 Da within 0.5 Da!)
    n_owners = 7
    owner_uid = np.array([10, 11, 12, 13, 14, 15, 16], dtype=np.int32)
    owner_hash = np.array([100, 101, 102, 103, 104, 105, 106], dtype=np.int64)
    owner_w = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64)
    owner_spec_off = np.arange(n_owners + 1, dtype=np.int64)
    owner_spec_rows = np.arange(n_owners, dtype=np.int64)
    h_shift = ADDUCT_MASS_SHIFT["[M+H]+"]
    neutral_masses = np.array([300.1000, 300.1000, 300.1000, 300.1020, 300.1000, 300.2500, 500.0000], dtype=np.float64)
    sp_pmz = neutral_masses + h_shift
    sp_add = np.full(n_owners, CORPUS_ADDUCT_ORDER.index("[M+H]+"), dtype=np.int32)
    sp_pol = np.ones(n_owners, dtype=np.int8)

    np.save(tmp_path / "owner_uid.npy", owner_uid)
    np.save(tmp_path / "owner_hash.npy", owner_hash)
    np.save(tmp_path / "owner_weight.npy", owner_w)
    np.save(tmp_path / "owner_spec_off.npy", owner_spec_off)
    np.save(tmp_path / "owner_spec_rows.npy", owner_spec_rows)
    np.save(tmp_path / "sp_pmz.npy", sp_pmz)
    np.save(tmp_path / "sp_add.npy", sp_add)
    np.save(tmp_path / "sp_pol.npy", sp_pol)

    stats = build_corpus_negatives(tmp_path, max_neg=4, ppm_tight=15.0, ppm_wide=100.0, fallback_da=0.5)
    assert stats["n_owners"] == n_owners

    c_off = np.load(tmp_path / "corpus_neg_off.npy")
    c_uid = np.load(tmp_path / "corpus_neg_uid.npy")
    c_hash = np.load(tmp_path / "corpus_neg_hash.npy")

    active_uids = set(owner_uid[owner_w > 0].tolist())
    assert set(c_uid.tolist()).issubset(active_uids), "Excluded/zero-weight owner leaked into corpus negatives!"
    assert 14 not in c_uid.tolist(), "Zero-weight owner uid=14 appeared as corpus negative!"

    # Owner 0 (300.1000) must get isomers 11, 12 + 6.7ppm neighbor 13 + 0.15 Da neighbor 15, never self (10), never excluded (14), never far (16)
    o0_uids = c_uid[c_off[0] : c_off[1]].tolist()
    o0_hashes = c_hash[c_off[0] : c_off[1]].tolist()
    assert 10 not in o0_uids and 100 not in o0_hashes
    assert 14 not in o0_uids and 16 not in o0_uids
    # First two must be the exact isomers (11, 12), third must be 6.7-ppm (13), fourth 0.15-Da (15)
    assert set(o0_uids[:2]) == {11, 12}
    assert o0_uids[2] == 13
    assert o0_uids[3] == 15

    # Owner 6 (500.0000) has no neighbors within 0.5 Da -> 0 edges
    assert c_off[6] == c_off[7]


def test_extract_mol_formula_features_exact_physics():
    """Verify exact elemental counts, H-sum, RDBE, N-parity, heteroatom presence, and empty-graph masking."""
    # Mol 0: pyridine C5H5N -> 5 C (elem 0, 1 H each = 5 H) + 1 N (elem 2, 0 H) -> RDBE = 5 - 2.5 + 0.5 + 1 = 4.0, N_parity = 1
    # Mol 1: empty graph (no atoms) -> has_graph=False, all features zero
    M_cap, R, L = 3, 1, 10
    g_feat = torch.zeros((R * L, 9), dtype=torch.uint8)
    g_kind = torch.zeros((R, L), dtype=torch.uint8)
    g_mol = torch.full((R, L), M_cap - 1, dtype=torch.int16)

    g_kind[0, 0] = 1
    g_mol[0, 0] = 0
    for a in range(5):
        g_kind[0, 1 + a] = 2
        g_mol[0, 1 + a] = 0
        g_feat[1 + a, 0] = 0  # C
        g_feat[1 + a, 2] = 1  # 1 attached H
    g_kind[0, 6] = 2
    g_mol[0, 6] = 0
    g_feat[6, 0] = 2  # N
    g_feat[6, 2] = 0  # 0 attached H

    f_mol, t_cont, t_bin, has_graph = extract_mol_formula_features(g_feat, g_kind, g_mol, M_cap)
    assert f_mol.shape == (M_cap, 32)
    assert t_cont.shape == (M_cap, 17)
    assert t_bin.shape == (M_cap, 11)
    assert bool(has_graph[0].item()) is True
    assert bool(has_graph[1].item()) is False
    # Exact log1p counts: C=5, H=5, N=1, O=0
    assert abs(t_cont[0, 0].item() - np.log1p(5.0)) < 1e-5
    assert abs(t_cont[0, 1].item() - np.log1p(5.0)) < 1e-5
    assert abs(t_cont[0, 2].item() - np.log1p(1.0)) < 1e-5
    assert abs(t_cont[0, 3].item() - 0.0) < 1e-5
    # Exact RDBE / 10 = 0.4
    assert abs(t_cont[0, 16].item() - 0.4) < 1e-5
    # Heteroatom presence: N (idx 0 of hetero) = 1, O (idx 1) = 0; N_parity (idx 10) = 1
    assert t_bin[0, 0].item() == 1.0
    assert t_bin[0, 1].item() == 0.0
    assert t_bin[0, 10].item() == 1.0
    # Empty graph is strictly zeroed
    assert (f_mol[1] == 0.0).all()
    assert (t_cont[1] == 0.0).all()
    assert (t_bin[1] == 0.0).all()


def test_v4_formula_head_end_to_end_and_scoring():
    """Verify v4 formula-consistency head gradients, aux loss, SwapGuard integration, and multi-scan scoring."""
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    cfg.d_form = 16
    cfg.alpha_form = 0.25
    model = Stage1UnifiedModel(cfg)
    mz, w, valid, pmz, adduct, polarity, ce, energy = _dummy_scans(B=8, P=cfg.p_max)

    z_spec, z_spec_form, form_raw = model.encode_spec_full(mz, w, valid, pmz, adduct, polarity, ce, energy)
    assert z_spec.shape == (8, cfg.n_spec_slots, cfg.d_sub)
    assert z_spec_form is not None and z_spec_form.shape == (8, 16)
    assert form_raw is not None and form_raw.shape == (8, 28)
    assert torch.allclose(z_spec_form.norm(dim=-1), torch.ones(8), atol=1e-4)

    # Build minimal synthetic packed graph for 12 molecules (8 truths + 4 decoys)
    N, M_cap, R, L = 12, 13, 3, 24
    g_feat = torch.zeros((R * L, 9), dtype=torch.uint8)
    g_kind = torch.zeros((R, L), dtype=torch.uint8)
    g_mol = torch.full((R, L), M_cap - 1, dtype=torch.int16)
    g_bond_pos = torch.zeros((R, 3 * L, 2), dtype=torch.uint8)
    g_bond = torch.zeros((R, 3 * L), dtype=torch.uint8)
    g_mol_tok = torch.zeros(M_cap, dtype=torch.int32)
    for m_i in range(N):
        r = m_i // 4
        c0 = (m_i % 4) * 5
        g_kind[r, c0] = 1
        g_mol[r, c0] = m_i
        g_mol_tok[m_i] = r * L + c0
        for a in range(3):
            g_kind[r, c0 + 1 + a] = 2
            g_mol[r, c0 + 1 + a] = m_i
            g_feat[r * L + c0 + 1 + a, 0] = 0 if a < 2 else (2 + (m_i % 3))  # C, C, N/O/P
            g_feat[r * L + c0 + 1 + a, 2] = 2
    fp_idx = torch.arange(N, dtype=torch.long) % 64
    fp_val = torch.ones(N, dtype=torch.float32)
    fp_row = torch.arange(N, dtype=torch.long)

    z_mol, z_mol_form, m_cont, m_bin, m_hg = model.encode_mol(
        g_feat, g_kind.reshape(-1), g_mol.reshape(-1), g_bond_pos, g_bond, g_mol_tok, fp_idx, fp_val, fp_row, N, return_formula=True
    )
    assert z_mol.shape == (N, cfg.n_mol_slots, cfg.d_sub)
    assert z_mol_form is not None and z_mol_form.shape == (N, 16)
    assert bool(m_hg.all().item()) is True

    cand_slot = torch.zeros((8, 4), dtype=torch.long)
    cand_slot[:, 0] = torch.arange(8)
    cand_slot[:, 1:] = torch.tensor([[8, 9, 10]] * 8)
    cand_valid = torch.ones((8, 4), dtype=torch.bool)
    mol_hash = torch.arange(100, 100 + N, dtype=torch.long)
    truth_hash = mol_hash[:8]
    cand_hash = mol_hash[cand_slot]

    loss, metrics = compute_stage1_unified_loss(
        z_spec, z_mol, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, model.tau(),
        z_spec_form=z_spec_form, z_mol_form=z_mol_form, form_pred_raw=form_raw,
        mol_form_cont=m_cont, mol_form_bin=m_bin, mol_has_graph=m_hg,
        alpha_form=cfg.alpha_form, w_form_aux=0.30, return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert "l_form_aux" in metrics and "pos_form_cos" in metrics
    loss.backward()
    assert model.spec.form_pred[0].weight.grad is not None
    assert model.mol_form_out[0].weight.grad is not None

    # Formula cosine term in score_scans_against_mols must boost matching formula
    s_same = score_scans_against_mols(
        z_spec[:2].detach(), z_mol[:2].detach(), tau=16.0, agg="colbert",
        z_scans_form=torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        z_mols_form=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        alpha_form=0.25,
    )
    s_no_f = score_scans_against_mols(z_spec[:2].detach(), z_mol[:2].detach(), tau=16.0, agg="colbert")
    assert (s_same[0] - s_no_f[0]).item() > 3.5  # +0.25 * 16.0 = +4.0
    assert abs((s_same[1] - s_no_f[1]).item()) < 1e-4


def test_v5_variance_centered_hub_global_and_form_ce_and_form_cond_hub():
    """Verify v5 fixes: (1) loss_hub_global is zero-mean variance (ignores constant ColBERT mean offset),
    (2) loss_form_ce masks same-formula isomers and supervises wrong-formula decoys cleanly,
    (3) loss_form_cond_hub penalizes wrong-spectrum formula variance with finite gradients."""
    torch.manual_seed(19)
    B, K, N, Q, M, D, Df = 8, 3, 12, 2, 2, 8, 6
    # All spectra and molecules share the exact same constant unit vector -> constant positive col_hub_cos = +1.0,
    # zero variance across molecules -> variance-centered loss_hub_global MUST be 0 (not 1.0 as in v4!).
    z_spec_const = F.normalize(torch.ones(B, Q, D), dim=-1)
    z_mol_const = F.normalize(torch.ones(N, M, D), dim=-1)
    cand_slot = torch.zeros(B, 1 + K, dtype=torch.long)
    cand_slot[:, 0] = torch.arange(B)
    cand_slot[:, 1] = (torch.arange(B) + 1) % B  # decoy 1: same formula as truth (will be masked in form_ce)
    cand_slot[:, 2] = 8                          # decoy 2: wrong formula
    cand_slot[:, 3] = 9                          # decoy 3: wrong formula
    cand_valid = torch.ones(B, 1 + K, dtype=torch.bool)
    mol_hash = torch.arange(200, 200 + N, dtype=torch.long)
    truth_hash = mol_hash[:B]
    cand_hash = mol_hash[cand_slot]
    polarity = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    tau = torch.tensor(16.0)

    _, m_const = compute_stage1_unified_loss(
        z_spec_const, z_mol_const, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, tau,
        w_hub_global=20.0, return_metrics=True,
    )
    assert m_const["l_hub_glob"] < 1e-6, f"Expected 0 variance-centered hub_global for constant embeddings, got {m_const['l_hub_glob']}"

    # Now test form_ce (with same-formula masking) and form_cond_hub with learnable embeddings
    z_spec = F.normalize(torch.randn(B, Q, D), dim=-1).requires_grad_(True)
    z_mol = F.normalize(torch.randn(N, M, D), dim=-1).requires_grad_(True)
    z_sf = F.normalize(torch.randn(B, Df), dim=-1).requires_grad_(True)
    z_mf = F.normalize(torch.randn(N, Df), dim=-1).requires_grad_(True)
    # Truths 0..B-1 share formula A; decoys 8..11 have distinct formula B
    mol_form_cont = torch.zeros(N, 17)
    mol_form_cont[:B, 0] = 2.0
    mol_form_cont[B:, 0] = 3.5
    mol_has_graph = torch.ones(N, dtype=torch.bool)

    loss, metrics = compute_stage1_unified_loss(
        z_spec, z_mol, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, tau,
        z_spec_form=z_sf, z_mol_form=z_mf,
        mol_form_cont=mol_form_cont, mol_has_graph=mol_has_graph,
        alpha_form=0.25, w_form_ce=0.25, w_form_cond_hub=10.0,
        return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert metrics["l_form_ce"] > 0.0
    assert metrics["l_form_chub"] >= 0.0
    loss.backward()
    assert z_sf.grad is not None and torch.isfinite(z_sf.grad).all()
    assert z_mf.grad is not None and torch.isfinite(z_mf.grad).all()

    # If truth perfectly matches z_sf (+1) and wrong-formula decoys are orthogonal (0), l_form_ce must be tiny
    # even though same-formula decoy 1 ALSO has cosine +1 (proving same-formula masking works!)
    z_sf_perf = torch.zeros(B, Df); z_sf_perf[:, 0] = 1.0
    z_mf_perf = torch.zeros(N, Df); z_mf_perf[:B, 0] = 1.0; z_mf_perf[B:, 1] = 1.0
    _, m_perf = compute_stage1_unified_loss(
        z_spec.detach(), z_mol.detach(), cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, polarity, tau,
        z_spec_form=z_sf_perf, z_mol_form=z_mf_perf,
        mol_form_cont=mol_form_cont, mol_has_graph=mol_has_graph,
        alpha_form=0.25, w_form_ce=0.25, w_form_cond_hub=10.0,
        return_metrics=True,
    )
    assert m_perf["l_form_ce"] < 1e-4, f"Same-formula decoy was not masked in form_ce: l_form_ce={m_perf['l_form_ce']}"


def test_minor_adduct_sampling_weights():
    """Verify non-[M+H]+/non-[M-H]- adducts get exact minor_adduct_mult upweight on scans & owners without leaking zero-weight owners."""
    import pytest

    idx_h = CORPUS_ADDUCT_ORDER.index("[M+H]+")
    idx_mh = CORPUS_ADDUCT_ORDER.index("[M-H]-")
    idx_na = CORPUS_ADDUCT_ORDER.index("[M+Na]+")
    idx_nh4 = CORPUS_ADDUCT_ORDER.index("[M+NH4]+")

    # 5 owners:
    #   0: [M+H]+ only (active, w=1.0)
    #   1: [M-H]- only (active, w=1.0)
    #   2: [M+H]+ and [M+Na]+ (active, w=1.0) -> minor owner!
    #   3: [M+NH4]+ only (excluded, w=0.0) -> MUST stay 0.0!
    #   4: 0 scans (active, w=1.0) -> handled cleanly, not boosted
    owner_w = np.array([1.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64)
    owner_spec_off = np.array([0, 1, 2, 4, 5, 5], dtype=np.int64)
    owner_spec_rows = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    sp_add = np.array([idx_h, idx_mh, idx_h, idx_na, idx_nh4], dtype=np.int32)
    sp_add_w = np.array([1.0, 1.4, 1.0, 2.5, 2.5], dtype=np.float32)

    # mult=1.0 preserves relative weights
    ow1, sw1 = compute_minor_adduct_sampling_weights(
        owner_w, owner_spec_off, owner_spec_rows, sp_add, sp_add_w, minor_adduct_mult=1.0
    )
    assert np.allclose(ow1, [0.25, 0.25, 0.25, 0.0, 0.25])
    assert np.allclose(sw1, sp_add_w)

    # mult=2.0 doubles scan weight for [M+Na]+ & [M+NH4]+ and doubles owner 2 relative to major-only owners
    ow2, sw2 = compute_minor_adduct_sampling_weights(
        owner_w, owner_spec_off, owner_spec_rows, sp_add, sp_add_w, minor_adduct_mult=2.0
    )
    assert np.isclose(ow2.sum(), 1.0)
    assert ow2[3] == 0.0, "Zero-weight excluded owner must remain strictly zero"
    assert np.isclose(ow2[2] / ow2[0], 2.0)
    assert np.isclose(ow2[1] / ow2[0], 1.0)
    assert np.isclose(ow2[4] / ow2[0], 1.0)
    assert np.allclose(sw2, [1.0, 1.4, 1.0, 5.0, 5.0])

    with pytest.raises(ValueError):
        compute_minor_adduct_sampling_weights(
            owner_w, owner_spec_off, owner_spec_rows, sp_add, sp_add_w, minor_adduct_mult=0.0
        )
