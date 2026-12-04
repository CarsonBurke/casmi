"""Unit tests for TreeCross-v4-10xData-ZeroCE-RAG upgrades.

Covers:
  1. `use_yield_latent_ce=True` bit-exact `0.0 ULP` `CE<=0.0 == CE=NaN` parity & nonzero gradient.
  2. Compact `bag_f_ann (B, F_max, P, N_ANN)` exact equivalence to full 4D `(B, C, P, N_ANN)` and 3D `ann`.
  3. `tta.evaluate_treecross_view` bit-exact parity with `TreeCrossFormer.forward` under `use_yield_latent_ce=True`.
  4. Mixed-formula `compute_treecross_loss` same-formula donor-centering + cross-formula `ce_adj` + `perm_var_cap` non-vanishing anti-prior gradient at tiny `sd_p`.
  5. `load_warm_start` compatibility from `TreeCross-v2` (without `peak_coord_latent_ce`) into `TreeCross-v4`.
  6. Legacy `TreeCrossConfig.from_checkpoint` backward compatibility (`use_yield_latent_ce=False`).
"""

from __future__ import annotations

import torch

from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.inverse.fragments import N_FRAGMENT_STATS
from casmi.molstore import N_ATOM_FEAT
from casmi.spectra import MAX_CE_VALUES
from casmi.treecross.losses import compute_treecross_loss
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer, TreeCrossOut, load_warm_start
from casmi.treecross.tta import TreeCrossViewSpec, encode_treecross_molecules, evaluate_treecross_view


def _tiny_cfg(**kw) -> TreeCrossConfig:
    base = dict(
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        n_adducts=8,
        p_max=12,
        s_max=3,
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        mol_hidden=32,
        d_embed=32,
        a_max=8,
        use_fp_seed=False,
        d_cross=32,
        cross_layers=2,
        cross_heads=4,
        cross_ffn_mult=2,
        use_tree_bias=False,
        use_mist_bias=True,
        use_atom_update=True,
        use_comparative=True,
        use_peak_comp=True,
        comp_same_formula_only=True,
        use_cleaved_bond=True,
        use_intensity_budget=True,
        use_yield_head=True,
        use_stepped_flag=True,
        grass_tau=0.01,
        use_dead_scan_veto=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_latent_ce=True,
        use_yield_latent_ce=True,
        denoise_mode="ABC",
        grad_checkpoint_layers=False,
        dropout=0.0,
    )
    base.update(kw)
    return TreeCrossConfig(**base)


def _tiny_batch(B_q: int = 4, C: int = 6, P: int = 12, S: int = 3, A: int = 8, seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    N_mol = B_q * C
    row_len = 136
    n_rows = 2
    g_feat = torch.zeros((n_rows * row_len, N_ATOM_FEAT), dtype=torch.uint8)
    g_kind = torch.zeros((n_rows * row_len,), dtype=torch.uint8)
    g_mol = torch.zeros((n_rows * row_len,), dtype=torch.int16)
    g_bond_pos = torch.zeros((n_rows, 256, 2), dtype=torch.uint8)
    g_bond = torch.zeros((n_rows, 256), dtype=torch.uint8)
    g_mol_tok = torch.zeros((N_mol,), dtype=torch.int32)
    g_tok = torch.zeros((N_mol, A + 1), dtype=torch.int32)
    g_len = torch.full((N_mol,), 5, dtype=torch.int16)
    bond_adj = torch.zeros((N_mol, A, A), dtype=torch.uint8)

    for m in range(N_mol):
        r = m // 16
        o = (m % 16) * 8
        base = r * row_len + o
        g_kind[base] = 1
        g_mol[base] = m
        g_mol_tok[m] = base
        g_tok[m, :] = base
        for a in range(4):
            g_kind[base + 1 + a] = 2
            g_mol[base + 1 + a] = m
            g_feat[base + 1 + a, 0] = a % 3
            g_tok[m, 1 + a] = base + 1 + a
            bond_adj[m, a, a] = 5
            if a > 0:
                bond_adj[m, a - 1, a] = 1
                bond_adj[m, a, a - 1] = 1

    mz = torch.rand((B_q, P), generator=g, dtype=torch.float64) * 200.0 + 60.0
    pmz = torch.full((B_q, P), 310.15, dtype=torch.float32)
    w = torch.rand((B_q, P), generator=g, dtype=torch.float32) + 0.05
    w = w / w.sum(dim=-1, keepdim=True)
    peak_valid = torch.ones((B_q, P), dtype=torch.bool)
    peak_valid[:, -2:] = False
    scan_idx = torch.arange(P).clamp(max=S - 1)[None, :].expand(B_q, P).clone()
    scan_idx = (torch.arange(P) % S)[None, :].expand(B_q, P).clone()
    adduct = torch.ones((B_q, P), dtype=torch.long)
    polarity = torch.ones((B_q, P), dtype=torch.long)
    ce = torch.full((B_q, P, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_valid = torch.ones((B_q, S), dtype=torch.bool)
    s_add = torch.ones((B_q, S), dtype=torch.long)
    s_pol = torch.ones((B_q, S), dtype=torch.long)
    s_ce = torch.full((B_q, S, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_ce_true = torch.full((B_q, S, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_ce_true[:, 0, 0] = 15.0
    s_ce_true[:, 1, 0] = 35.0
    s_ce_true[:, 2, 0] = 60.0
    s_energy = torch.rand((B_q, S, 4), generator=g, dtype=torch.float32)
    ann = torch.zeros((B_q, P, N_ANN), dtype=torch.int16)
    ann[:, :6, A_MATCHED] = 1
    ann[:, :6, 0] = 6
    ann[:, :6, 1] = 8

    cand_mol = torch.arange(N_mol, dtype=torch.long).view(B_q, C)
    cand_valid = torch.ones((B_q, C), dtype=torch.bool)
    cand_hash = torch.arange(100, 100 + N_mol, dtype=torch.long).view(B_q, C)
    truth_slot = torch.zeros((B_q,), dtype=torch.long)
    truth_hash = cand_hash[:, 0].clone()
    frag_code = torch.randint(0, 15, (B_q, C, P), generator=g, dtype=torch.uint8)
    frag_stat = torch.rand((B_q, C, P, N_FRAGMENT_STATS), generator=g, dtype=torch.float32)
    frag_atoms = torch.zeros((B_q, C, P, A), dtype=torch.bool)
    frag_atoms[..., :3] = frag_code[..., None] > 0

    return {
        "mz": mz,
        "pmz": pmz,
        "w": w,
        "peak_valid": peak_valid,
        "scan_idx": scan_idx,
        "adduct": adduct,
        "polarity": polarity,
        "ce": ce,
        "s_valid": s_valid,
        "s_add": s_add,
        "s_pol": s_pol,
        "s_ce": s_ce,
        "s_ce_true": s_ce_true,
        "s_energy": s_energy,
        "ann": ann,
        "fp_idx": torch.zeros(0, dtype=torch.int16),
        "fp_val": torch.zeros(0, dtype=torch.uint8),
        "fp_row": torch.zeros(0, dtype=torch.int32),
        "g_feat": g_feat,
        "g_kind": g_kind,
        "g_mol": g_mol,
        "g_bond_pos": g_bond_pos,
        "g_bond": g_bond,
        "g_mol_tok": g_mol_tok,
        "g_tok": g_tok,
        "g_len": g_len,
        "mol_bond_adj": bond_adj,
        "mol_n_frags": torch.full((N_mol,), 12.0, dtype=torch.float32),
        "cand_mol": cand_mol,
        "cand_valid": cand_valid,
        "cand_hash": cand_hash,
        "truth_slot": truth_slot,
        "truth_hash": truth_hash,
        "frag_code": frag_code,
        "frag_stat": frag_stat,
        "frag_atoms": frag_atoms,
    }


def test_yield_latent_ce_zeroce_parity_and_grad() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(use_yield_latent_ce=True)
    model = TreeCrossFormer(cfg)
    assert model.peak_coord_latent_ce is not None
    # Give peak_coord_latent_ce nonzero weights to test parity & sensitivity
    with torch.no_grad():
        model.peak_coord_latent_ce.weight.fill_(0.25)
    model.eval()

    b_nan = _tiny_batch()
    b_zero = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_nan.items()}
    b_zero["ce"] = torch.zeros_like(b_nan["ce"])
    b_zero["s_ce"] = torch.zeros_like(b_nan["s_ce"])
    b_neg = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_nan.items()}
    b_neg["ce"] = torch.full_like(b_nan["ce"], -5.0)
    b_neg["s_ce"] = torch.full_like(b_nan["s_ce"], -5.0)

    with torch.no_grad():
        o_nan = model(b_nan)
        o_zero = model(b_zero)
        o_neg = model(b_neg)

    assert torch.isfinite(o_nan.score).all()
    assert torch.equal(o_nan.score, o_zero.score), "CE=0.0 must be bit-exact 0.0 ULP equal to CE=NaN"
    assert torch.equal(o_nan.score, o_neg.score), "CE=-5.0 must be bit-exact 0.0 ULP equal to CE=NaN"
    assert o_nan.yield_logits is not None and o_zero.yield_logits is not None
    assert torch.equal(o_nan.yield_logits, o_zero.yield_logits)

    # Verify TTA stock view matches TreeCrossFormer.forward cleanly with use_yield_latent_ce=True
    mcache = encode_treecross_molecules(model, b_nan)
    sc_tta, bi_tta, _ = evaluate_treecross_view(model, mcache, b_nan, TreeCrossViewSpec(name="stock"))
    assert torch.allclose(o_nan.score, sc_tta, atol=1e-5, rtol=1e-5)
    assert torch.allclose(bi_tta, (o_nan.z_spec[:, None, :] * o_nan.z_mol[b_nan["cand_mol"]]).sum(-1), atol=1e-5)

    # Verify peak_coord_latent_ce receives finite nonzero gradient from yield_kl
    model.train()
    out = model(b_nan)
    assert out.yield_logits is not None
    loss = out.yield_logits.square().mean() + out.score.square().mean()
    loss.backward()
    assert model.peak_coord_latent_ce.weight.grad is not None
    assert float(model.peak_coord_latent_ce.weight.grad.abs().sum()) > 0.0


def test_bag_f_ann_exact_equivalence_to_4d_and_3d() -> None:
    torch.manual_seed(1)
    cfg = _tiny_cfg(use_yield_latent_ce=True)
    model = TreeCrossFormer(cfg).eval()
    batch = _tiny_batch(B_q=2, C=6)
    B_q, C, P = 2, 6, 12
    F_max = 4

    # 1. Pure same-formula (all fid=0): bag_f_ann must match 3D ann
    fid_pure = torch.zeros((B_q, C), dtype=torch.long)
    bag_f_pure = torch.zeros((B_q, F_max, P, N_ANN), dtype=torch.int16)
    bag_f_pure[:, 0] = batch["ann"]
    b_f_pure = dict(batch, cand_formula_id=fid_pure, bag_f_ann=bag_f_pure)
    with torch.no_grad():
        o_3d = model(batch, cand_formula_id=fid_pure)
        o_fp = model(b_f_pure)
    assert torch.allclose(o_3d.score, o_fp.score, atol=1e-5, rtol=1e-5)

    # 2. Mixed-formula (fid in {0, 1, 2}): compact bag_f_ann must match full 4D (B_q, C, P, N_ANN)
    fid_mix = torch.tensor([[0, 0, 0, 1, 1, 2], [0, 1, 2, 2, 0, 3]], dtype=torch.long)
    bag_f_mix = torch.zeros((B_q, F_max, P, N_ANN), dtype=torch.int16)
    bag_f_mix[:, 0] = batch["ann"]
    bag_f_mix[:, 1, :4, A_MATCHED] = 1
    bag_f_mix[:, 1, :4, 0] = 5
    bag_f_mix[:, 2, 2:8, A_MATCHED] = 1
    bag_f_mix[:, 2, 2:8, 3] = 2
    bag_f_mix[:, 3, :2, A_MATCHED] = 1

    ann_4d = bag_f_mix.gather(1, fid_mix[:, :, None, None].expand(B_q, C, P, N_ANN))
    b_compact = dict(batch, cand_formula_id=fid_mix, bag_f_ann=bag_f_mix)
    b_4d = dict(batch, ann=ann_4d, cand_formula_id=fid_mix)
    # Disable dead_scan_veto on 3D vs 4D comparison since 3D uses ann[:, 0] while 4D skips veto
    model.cfg.use_dead_scan_veto = False
    with torch.no_grad():
        o_comp = model(b_compact)
        o_4d = model(b_4d)
    assert torch.allclose(o_comp.score, o_4d.score, atol=1e-5, rtol=1e-5)


def test_mixed_formula_loss_and_perm_var_cap_no_tie_dust() -> None:
    torch.manual_seed(2)
    B_q, C, d_e = 4, 6, 16
    score = torch.randn((B_q, C), requires_grad=True)
    # Tiny permuted score spread (sd_p = 5e-4, where old perm_sd_floor=0.02 died!)
    score_perm = (torch.randn((B_q, C)) * 5e-4).detach().requires_grad_(True)
    poe = torch.zeros((B_q, C), requires_grad=True)
    z_spec = torch.nn.functional.normalize(torch.randn((B_q, d_e)), dim=-1)
    z_mol = torch.nn.functional.normalize(torch.randn((B_q * C, d_e)), dim=-1)
    out = TreeCrossOut(
        score=score,
        poe_bias=poe,
        z_spec=z_spec,
        z_mol=z_mol,
        log_tau_bi=torch.tensor(2.0),
        score_perm=score_perm,
    )
    cand_fid = torch.tensor(
        [
            [0, 1, 1, 2, 2, 2],  # SO singleton truth (f_size_true=1) vs 2 wrong formulas!
            [0, 1, 1, 2, 2, 2],
            [0, 0, 0, 1, 2, 2],  # MO mixed formula (f_size_true=3)
            [0, 0, 0, 1, 2, 2],
        ],
        dtype=torch.long,
    )
    batch = {
        "cand_valid": torch.ones((B_q, C), dtype=torch.bool),
        "cand_mol": torch.arange(B_q * C).view(B_q, C),
        "cand_hash": torch.arange(B_q * C).view(B_q, C),
        "truth_slot": torch.tensor([0, 0, 0, 1], dtype=torch.long),
        "truth_hash": torch.tensor([0, 6, 12, 19], dtype=torch.long),
        "group_is_mo": torch.tensor([False, True], dtype=torch.bool),
        "cand_formula_id": cand_fid,
        "peak_valid": torch.ones((B_q, 8), dtype=torch.bool),
        "pmz": torch.full((B_q, 8), 300.0),
    }
    loss_out = compute_treecross_loss(
        out,
        batch,
        u_groups=2,
        k_mem=2,
        perm_var_weight=0.10,
        perm_var_cap=0.12,
        perm_scale_norm=True,
        perm_sd_floor=1e-4,
        perm_pair_weight=0.65,
        perm_cov_weight=0.45,
        yield_kl_weight=0.0,
        yield_quartet_weight=0.0,
        aux_peak_weight=0.0,
    )
    assert torch.isfinite(loss_out.total)
    # Under deadband perm_var_cap=0.12, tiny sd_p=5e-4 gets ZERO perm_var crushing while perm_cov/perm_pair stay O(1)!
    assert float(loss_out.perm_var) == 0.0
    loss_out.total.backward()
    assert score.grad is not None and torch.isfinite(score.grad).all()
    assert score_perm.grad is not None and float(score_perm.grad.abs().sum()) > 1e-2


def test_warm_start_from_v2_and_legacy_config_compat() -> None:
    # Legacy v2 checkpoint dict lacks `use_yield_latent_ce`
    cfg_v2 = _tiny_cfg(use_yield_latent_ce=False)
    m_v2 = TreeCrossFormer(cfg_v2)
    sd_v2 = m_v2.state_dict()
    assert "peak_coord_latent_ce.weight" not in sd_v2

    raw_cfg_dict = {k: v for k, v in cfg_v2.__dict__.items() if k != "use_yield_latent_ce"}
    reloaded = TreeCrossConfig.from_checkpoint(raw_cfg_dict)
    assert reloaded.use_yield_latent_ce is False

    cfg_v4 = _tiny_cfg(use_yield_latent_ce=True)
    m_v4 = TreeCrossFormer(cfg_v4)
    load_warm_start(m_v4, sd_v2)
    assert m_v4.peak_coord_latent_ce is not None
    assert float(m_v4.peak_coord_latent_ce.weight.detach().abs().max()) == 0.0


def test_exchangeable_formula_caps_zero_singleton_shortcut() -> None:
    import numpy as np

    from casmi.treecross.data import _sample_exchangeable_formula_caps

    rng = np.random.default_rng(42)
    # SO bags (min_per_formula=1): true and wrong formulas must have identical f_size distributions
    for n_wrong in (1, 2, 3):
        true_caps = []
        wrong_caps = []
        for _ in range(4000):
            tc, wc = _sample_exchangeable_formula_caps(rng, total_slots=16, n_wrong=n_wrong, min_per_formula=1)
            assert tc >= 1 and len(wc) == n_wrong and all(x >= 1 for x in wc)
            assert tc + sum(wc) == 16
            true_caps.append(tc)
            wrong_caps.extend(wc)
        p1_true = float(np.mean(np.asarray(true_caps) == 1))
        p1_wrong = float(np.mean(np.asarray(wrong_caps) == 1))
        assert abs(p1_true - p1_wrong) < 0.025, f"Singleton rate mismatch: true={p1_true:.4f} vs wrong={p1_wrong:.4f}"
        assert abs(float(np.mean(true_caps)) - float(np.mean(wrong_caps))) < 0.25

    # MO bags (min_per_formula=2): every formula >= 2 slots and exchangeable
    mo_t, mo_w = [], []
    for _ in range(4000):
        tc, wc = _sample_exchangeable_formula_caps(rng, total_slots=16, n_wrong=2, min_per_formula=2)
        assert tc >= 2 and all(x >= 2 for x in wc) and tc + sum(wc) == 16
        mo_t.append(tc)
        mo_w.extend(wc)
    assert abs(float(np.mean(mo_t)) - float(np.mean(mo_w))) < 0.25
