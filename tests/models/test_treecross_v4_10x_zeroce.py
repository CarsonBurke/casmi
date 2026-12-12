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
    # With formula-label-blind _apply_dead_scan_veto, compact bag_f_ann must match 4D ann EVEN with veto enabled!
    assert model.cfg.use_dead_scan_veto is True
    with torch.no_grad():
        o_comp = model(b_compact)
        o_4d = model(b_4d)
    assert torch.allclose(o_comp.score, o_4d.score, atol=1e-5, rtol=1e-5)
    assert o_comp.ce_hat is not None and o_4d.ce_hat is not None
    assert torch.allclose(o_comp.ce_hat, o_4d.ce_hat, atol=1e-6, rtol=1e-6)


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

    # P1-1 shared availability bound: C=4, wrong pool=1 -> shared_max=1 -> strictly (1, [1]), zero leak!
    for _ in range(200):
        tc, wc = _sample_exchangeable_formula_caps(rng, total_slots=4, n_wrong=1, min_per_formula=1, max_per_formula=1)
        assert (tc, wc) == (1, [1])

    # Bounded DP (n_f=4, C=16, max_per_formula=5): exact symmetry across all realized sizes
    t_cnt = np.zeros(6, dtype=np.int64)
    a_cnt = np.zeros(6, dtype=np.int64)
    for _ in range(6000):
        tc, wc = _sample_exchangeable_formula_caps(rng, total_slots=16, n_wrong=3, min_per_formula=1, max_per_formula=5)
        assert 1 <= tc <= 5 and all(1 <= x <= 5 for x in wc) and tc + sum(wc) == 16
        t_cnt[tc] += 1
        a_cnt[tc] += 1
        for x in wc:
            a_cnt[x] += 1
    for s in range(1, 6):
        assert a_cnt[s] > 100
        assert abs(t_cnt[s] / a_cnt[s] - 0.25) < 0.025

    # P1-2: infeasible inputs must strictly raise ValueError
    import pytest

    with pytest.raises(ValueError):
        _sample_exchangeable_formula_caps(rng, total_slots=4, n_wrong=4, min_per_formula=1)
    with pytest.raises(ValueError):
        _sample_exchangeable_formula_caps(rng, total_slots=4, n_wrong=2, min_per_formula=2)
    with pytest.raises(ValueError):
        _sample_exchangeable_formula_caps(rng, total_slots=8, n_wrong=1, min_per_formula=3, max_per_formula=2)
    with pytest.raises(ValueError):
        _sample_exchangeable_formula_caps(rng, total_slots=8, n_wrong=1, min_per_formula=0)


def test_emitted_mixed_slates_marginal_invariance_and_zero_perm_collision() -> None:
    """End-to-end check on emitted TreeCrossBatchDataset batches: P1-1 marginal invariance, P1-2 cap, P1-4 zero collision."""
    from types import SimpleNamespace

    import numpy as np

    from casmi.inverse.annotate import N_ELEMENTS
    from casmi.inverse.store import ANN_BYTES
    from casmi.treecross.data import CorpusIndex, TreeCrossBatchDataset

    # Build a tiny synthetic CorpusIndex with deliberately ASYMMETRIC pool sizes (1, 2, 3, 10)
    # all within 20 ppm (same nominal mass via C/H/N/O swaps)
    n_mo = 4
    n_so = 4
    n_corpus = n_mo * 2 + n_so  # 12 owners
    grp_owner_off = np.array([0, 2, 4, 6, 8], dtype=np.int64)
    grp_owners = np.arange(8, dtype=np.int64)
    # Deliberately asymmetric DB decoy counts per MO group: [8, 0, 1, 8]
    grp_decoy_off = np.array([0, 8, 8, 9, 17], dtype=np.int64)
    grp_decoys = np.arange(17, dtype=np.int64)
    # 4 MO + 4 SO formulas all with near-identical mass (~300 Da, within 0.004 Da)
    base_f = np.zeros((n_mo + n_so, N_ELEMENTS), dtype=np.int16)
    # Use small variations of C/H/N/O all within 0.005 Da mass window (floor tol is 0.005 Da!)
    for i in range(n_mo + n_so):
        base_f[i, 0] = 15  # C
        base_f[i, 1] = 20 + i  # distinct formulas
    grp_formula = base_f[:n_mo].copy()
    so_formula = base_f[n_mo:].copy()
    # Set xf_mass_sorted artificially identical so all 8 formulas are 20ppm neighbors!
    xf_formula = np.vstack([grp_formula, so_formula])
    xf_is_mo = np.array([True] * n_mo + [False] * n_so, dtype=np.bool_)
    xf_local_id = np.array(list(range(n_mo)) + list(range(n_so)), dtype=np.int32)
    xf_order = np.arange(n_mo + n_so, dtype=np.int32)
    xf_mass_sorted = np.full(n_mo + n_so, 300.0, dtype=np.float64)

    so_owners = np.arange(8, 12, dtype=np.int64)
    # Deliberately asymmetric SO decoy counts: [0, 0, 1, 8] -> pool sizes [1, 1, 2, 9]!
    so_decoy_off = np.array([0, 0, 0, 1, 9], dtype=np.int64)
    so_decoys = np.arange(17, 26, dtype=np.int64)

    n_sp = n_corpus * 2
    owner_spec_off = np.arange(0, n_sp + 1, 2, dtype=np.int64)
    owner_spec_rows = np.arange(n_sp, dtype=np.int64)
    empty_off = np.zeros(n_corpus + 1, dtype=np.int64)
    empty_arr = np.zeros(0, dtype=np.int64)

    idx = CorpusIndex(
        grp_owner_off=grp_owner_off,
        grp_owners=grp_owners,
        grp_decoy_off=grp_decoy_off,
        grp_decoys=grp_decoys,
        grp_formula=grp_formula,
        grp_weights=np.full(n_mo, 1.0 / n_mo, dtype=np.float64),
        owner_spec_off=owner_spec_off,
        owner_spec_rows=owner_spec_rows,
        owner_hash=np.arange(1000, 1000 + n_corpus, dtype=np.int64),
        owner_weight=np.ones(n_corpus, dtype=np.float64),
        decoy_hash=np.arange(2000, 2030, dtype=np.int64),
        owner_sw_off=empty_off,
        owner_sw_rows=empty_arr,
        sw_hash=empty_arr,
        owner_gen_off=empty_off,
        owner_gen_rows=empty_arr,
        gen_hash=empty_arr,
        sp_precursor_mz=np.full(n_sp, 301.0, dtype=np.float64),
        sp_adduct_id=np.zeros(n_sp, dtype=np.int32),
        sp_polarity=np.ones(n_sp, dtype=np.int8),
        sp_ce=np.full((n_sp, MAX_CE_VALUES), 30.0, dtype=np.float32),
        adduct_deltas=np.array([[1.007276, 0.0]], dtype=np.float64),
        receipt={},
        so_owners=so_owners,
        so_decoy_off=so_decoy_off,
        so_decoys=so_decoys,
        so_formula=so_formula,
        so_weights=np.full(n_so, 1.0 / n_so, dtype=np.float64),
        sp_charge=np.ones(n_sp, dtype=np.int8),
        xf_formula=xf_formula,
        xf_is_mo=xf_is_mo,
        xf_local_id=xf_local_id,
        xf_order=xf_order,
        xf_mass_sorted=xf_mass_sorted,
    )

    stub_sp = SimpleNamespace(
        peak_off=np.arange(0, n_sp * 4 + 1, 4, dtype=np.int64),
        mz=np.tile(np.array([100.0, 150.0, 200.0, 250.0], dtype=np.float64), n_sp),
        inten=np.tile(np.array([0.5, 0.4, 0.3, 0.2], dtype=np.float32), n_sp),
        ann=np.zeros((n_sp * 4, ANN_BYTES), dtype=np.uint8),
    )

    class _StubDS(TreeCrossBatchDataset):
        def _open_stores(self):
            return stub_sp

    # 1. Verify P1-2: C=5, K=2, xform_f_max=4 -> F_mix = floor(5/2) = 2 (never >2 formulas!)
    ds = _StubDS(
        idx,
        u_groups=4,
        u_single_owner=2,
        k_mem=2,
        cands=5,
        p_max=12,
        s_max=2,
        a_max=8,
        perm_queries=8,
        xform_cand_prob=1.0,
        xform_f_max=4,
        xform_tol_ppm=1e6,
        seed=123,
    )
    it = iter(ds)
    true_by_sz: dict[int, int] = {}
    tot_by_sz: dict[int, int] = {}
    for _ in range(300):
        b = next(it)
        fid = b["cand_formula_id"]
        cv = b["cand_valid"]
        ts = b["truth_slot"]
        th = b["truth_hash"]
        ch = b["cand_hash"]
        is_mo = b["group_is_mo"]
        # P1-4: check zero collision on every valid perm row!
        pq = b["perm_q_idx"]
        pv = b["perm_valid"]
        for bp in range(len(pq)):
            if pv[bp]:
                donor_h = int(th[pq[bp]])
                assert donor_h not in set(ch[bp, cv[bp]].tolist())
        # Check every group (u=0..3, query k=0)
        for u in range(4):
            bq = u * 2
            v_fids = fid[bq, cv[bq]]
            uniq, cnts = np.unique(v_fids, return_counts=True)
            assert len(uniq) <= 2, f"Violated floor(C/K)=2: got {len(uniq)} formulas"
            if len(uniq) >= 2:
                if is_mo[u]:
                    assert all(c >= 2 for c in cnts), f"MO bag has formula < K=2: {cnts}"
                tfid = int(fid[bq, ts[bq]])
                for f_val, sz in zip(uniq.tolist(), cnts.tolist(), strict=True):
                    tot_by_sz[sz] = tot_by_sz.get(sz, 0) + 1
                    if f_val == tfid:
                        true_by_sz[sz] = true_by_sz.get(sz, 0) + 1

    assert len(tot_by_sz) >= 2
    for sz, n_tot in tot_by_sz.items():
        if n_tot >= 80:
            rate = true_by_sz.get(sz, 0) / n_tot
            assert abs(rate - 0.5) < 0.06, f"Realized size {sz} leaks label: P(true|size={sz})={rate:.3f} (n={n_tot})"


def test_dead_scan_veto_formula_label_blind_and_permutation_invariant() -> None:
    """P1-3 + P2-1: mixed-slate dead-scan veto & TTA ignore batch['ann'] and are formula-order invariant."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(use_dead_scan_veto=True, use_yield_latent_ce=True)
    model = TreeCrossFormer(cfg).eval()
    batch = _tiny_batch(B_q=2, C=6, P=12, S=3)
    B_q, P = 2, 12
    F_max = 3
    fid = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 0]], dtype=torch.long)
    bag_f_ann = torch.zeros((B_q, F_max, P, N_ANN), dtype=torch.int16)
    # Scan 0 (peaks 0,3,6,9): matched ONLY by formula 1 (not formula 0!)
    # Scan 1 (peaks 1,4,7,10): matched ONLY by formula 0
    # Scan 2 (peaks 2,5,8,11): matched by NONE (truly dead!)
    s0_pk = batch["scan_idx"][0] == 0
    s1_pk = batch["scan_idx"][0] == 1
    bag_f_ann[:, 0, s1_pk, A_MATCHED] = 1
    bag_f_ann[:, 0, s1_pk, 0] = 6
    bag_f_ann[:, 1, s0_pk, A_MATCHED] = 1
    bag_f_ann[:, 1, s0_pk, 0] = 5
    bag_f_ann[:, 2, s1_pk, A_MATCHED] = 1
    bag_f_ann[:, 2, s1_pk, 3] = 2

    b_a = dict(batch, cand_formula_id=fid, bag_f_ann=bag_f_ann, ann=bag_f_ann[:, 0].clone())
    # Corrupt batch["ann"] completely (all zeros): must have 0.0 ULP effect on score & ce_hat!
    b_corrupt_ann = dict(b_a, ann=torch.zeros_like(batch["ann"]))

    # Permute formula IDs: 0->2, 1->0, 2->1
    perm_f = torch.tensor([1, 2, 0], dtype=torch.long)  # new_bag[:, new_id] = old_bag[:, perm_f[new_id]]
    inv_perm_f = torch.tensor([2, 0, 1], dtype=torch.long)
    b_perm = dict(
        b_a,
        cand_formula_id=inv_perm_f[fid],
        bag_f_ann=bag_f_ann[:, perm_f],
        ann=torch.zeros_like(batch["ann"]),
    )

    with torch.no_grad():
        oa = model(b_a)
        oc = model(b_corrupt_ann)
        op = model(b_perm)
    assert torch.equal(oa.score, oc.score), "Mixed-slate forward must ignore batch['ann'] when bag_f_ann is provided"
    assert oa.ce_hat is not None and oc.ce_hat is not None and op.ce_hat is not None
    assert torch.equal(oa.ce_hat, oc.ce_hat)
    assert torch.allclose(oa.score, op.score, atol=1e-5, rtol=1e-5)
    assert torch.allclose(oa.ce_hat, op.ce_hat, atol=1e-6, rtol=1e-6)

    # P2-1: TTA stock view must match model.forward on compact mixed slate AND be formula-order invariant!
    mc_a = encode_treecross_molecules(model, b_a)
    mc_p = encode_treecross_molecules(model, b_perm)
    sc_tta_a, _, _ = evaluate_treecross_view(model, mc_a, b_a, TreeCrossViewSpec(name="stock"))
    sc_tta_p, _, _ = evaluate_treecross_view(model, mc_p, b_perm, TreeCrossViewSpec(name="stock"))
    assert torch.allclose(oa.score, sc_tta_a, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sc_tta_a, sc_tta_p, atol=1e-5, rtol=1e-5)

    # Also verify veto_dead TTA view is formula-order invariant
    sc_v_a, _, _ = evaluate_treecross_view(model, mc_a, b_a, TreeCrossViewSpec(name="veto_dead", veto_dead_scans=True))
    sc_v_p, _, _ = evaluate_treecross_view(model, mc_p, b_perm, TreeCrossViewSpec(name="veto_dead", veto_dead_scans=True))
    assert torch.allclose(sc_v_a, sc_v_p, atol=1e-5, rtol=1e-5)


def test_cross_view_uses_mixed_annotations_and_latent_ce() -> None:
    """P2-1: cross-view scoring must use cv_bag_f_ann and view-specific ce_hat (matching direct forward)."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(use_dead_scan_veto=True, use_yield_latent_ce=True)
    model = TreeCrossFormer(cfg).eval()
    with torch.no_grad():
        assert model.peak_coord_latent_ce is not None
        model.peak_coord_latent_ce.weight.fill_(0.35)
    b = _tiny_batch(B_q=4, C=6, P=12, S=3)
    fid = torch.tensor([[0, 0, 1, 1, 2, 2]] * 4, dtype=torch.long)
    bag_f = torch.zeros((4, 3, 12, N_ANN), dtype=torch.int16)
    bag_f[:, 0] = b["ann"]
    bag_f[:, 1, :5, A_MATCHED] = 1
    bag_f[:, 1, :5, 0] = 4
    bag_f[:, 2, 3:8, A_MATCHED] = 1
    bag_f[:, 2, 3:8, 2] = 3
    b["cand_formula_id"] = fid
    b["bag_f_ann"] = bag_f

    # Attach cross-view keys identical to queries 0..1
    cv_idx = torch.tensor([0, 1], dtype=torch.long)
    b_cv = dict(b)
    b_cv["cv_q_idx"] = cv_idx
    b_cv["cv_bag_f_ann"] = bag_f[:2].clone()
    for k in ("mz", "pmz", "w", "peak_valid", "scan_idx", "adduct", "polarity", "ce",
              "s_valid", "s_add", "s_pol", "s_ce", "s_energy", "ann",
              "frag_code", "frag_stat", "frag_atoms"):
        b_cv[f"cv_{k}"] = b[k][:2].clone()

    with torch.no_grad():
        out = model(b_cv)
    assert out.score_cv is not None
    assert torch.allclose(out.score[:2], out.score_cv, atol=1e-5, rtol=1e-5)


def test_latent_ce_nan_safety_and_yield_intensity_independence() -> None:
    """P2-2: NaN inputs never poison ce_hat/score/yield; YieldHead is intensity-free on known CE & detaches ce_hat."""
    import numpy as np

    from casmi.treecross.data import _scan_energy_features

    # 1. _scan_energy_features sanitizes NaN/Inf cleanly
    e_nan = _scan_energy_features(np.array([100.0, np.nan, 200.0]), np.array([np.nan, 0.5, np.inf]), float("nan"))
    assert np.isfinite(e_nan).all()

    # 2. estimate_latent_ce & zero-init peak_coord_latent_ce never emit NaNs even when s_energy/pmz have NaN
    torch.manual_seed(17)
    cfg = _tiny_cfg(use_yield_latent_ce=True)
    model = TreeCrossFormer(cfg).eval()
    b = _tiny_batch(B_q=2, C=4)
    b_nan = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    b_nan["s_energy"][:, 2, :] = float("nan")
    b_nan["s_valid"][:, 2] = False
    b_nan["s_energy"][0, 0, 1] = float("nan")
    with torch.no_grad():
        out_nan = model(b_nan)
    assert out_nan.ce_hat is not None and torch.isfinite(out_nan.ce_hat).all()
    assert torch.isfinite(out_nan.score).all()
    assert out_nan.yield_logits is not None and torch.isfinite(out_nan.yield_logits).all()

    # 3. On known-CE scans, YieldHead is 0.0 ULP invariant to observed intensities w / s_energy
    with torch.no_grad():
        assert model.peak_coord_latent_ce is not None
        model.peak_coord_latent_ce.weight.fill_(0.5)
    b_known = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    b_known["ce"].fill_(30.0)
    b_known["s_ce"].fill_(30.0)
    b_known_w = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_known.items()}
    b_known_w["w"] = b_known["w"].flip(-1)
    b_known_w["s_energy"] = b_known["s_energy"] * 0.25 + 0.5
    with torch.no_grad():
        y1 = model(b_known).yield_logits
        y2 = model(b_known_w).yield_logits
    assert y1 is not None and y2 is not None
    assert torch.equal(y1, y2), "Known-CE YieldHead must be 0.0 ULP intensity-free!"

    # 4. On Zero-CE scans, yield loss must NOT backprop into latent_ce_est, while updating peak_coord_latent_ce
    model.train()
    model.zero_grad(set_to_none=True)
    out_z = model(b)
    assert out_z.yield_logits is not None
    out_z.yield_logits.square().mean().backward()
    assert model.peak_coord_latent_ce.weight.grad is not None
    assert float(model.peak_coord_latent_ce.weight.grad.abs().sum()) > 0.0
    assert model.spec.latent_ce_est is not None
    for p in model.spec.latent_ce_est.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0


def test_swapguard_masks_colliding_donors_and_legacy_eps_parity() -> None:
    """P1-4 + P2-3: colliding SwapGuard donors are masked out cleanly; uncapped perm_scale_norm keeps 1e-8 parity."""
    torch.manual_seed(19)
    B_q, C, d_e = 4, 6, 16
    score = torch.randn((B_q, C), requires_grad=True)
    score_perm = torch.randn((B_q, C), requires_grad=True)
    poe = torch.zeros((B_q, C), requires_grad=True)
    z_spec = torch.nn.functional.normalize(torch.randn((B_q, d_e)), dim=-1)
    z_mol = torch.nn.functional.normalize(torch.randn((B_q * C, d_e)), dim=-1)
    out = TreeCrossOut(
        score=score, poe_bias=poe, z_spec=z_spec, z_mol=z_mol,
        log_tau_bi=torch.tensor(2.0), score_perm=score_perm,
    )
    cand_hash = torch.arange(100, 100 + B_q * C).view(B_q, C)
    truth_hash = cand_hash[:, 0].clone()
    # Force group 0's slate to contain group 1's truth hashes (colliding donors!)
    cand_hash[0, 4] = truth_hash[2]
    cand_hash[0, 5] = truth_hash[3]
    cand_hash[1, 4] = truth_hash[2]
    cand_hash[1, 5] = truth_hash[3]
    batch = {
        "cand_valid": torch.ones((B_q, C), dtype=torch.bool),
        "cand_mol": torch.arange(B_q * C).view(B_q, C),
        "cand_hash": cand_hash,
        "truth_slot": torch.zeros((B_q,), dtype=torch.long),
        "truth_hash": truth_hash,
        "group_is_mo": torch.tensor([False, False], dtype=torch.bool),
        "perm_q_idx": torch.tensor([2, 3, 0, 1], dtype=torch.long),
        "peak_valid": torch.ones((B_q, 8), dtype=torch.bool),
        "pmz": torch.full((B_q, 8), 300.0),
    }
    loss_out = compute_treecross_loss(
        out, batch, u_groups=2, k_mem=2,
        perm_var_cap=0.0, perm_scale_norm=True, perm_sd_floor=0.02,
        yield_kl_weight=0.0, yield_quartet_weight=0.0, aux_peak_weight=0.0,
    )
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()
    assert score_perm.grad is not None
    # Group 0 (rows 0, 1) collided with donors 2, 3 -> MUST receive zero perm gradient!
    assert float(score_perm.grad[:2].abs().max()) == 0.0
    # Group 1 (rows 2, 3) had clean donors 0, 1 -> MUST receive nonzero perm gradient!
    assert float(score_perm.grad[2:].abs().sum()) > 0.0


def test_hard_mining_uses_full_fp_dim_and_counts() -> None:
    """P2-4: _mine_tanimoto_hard_decoys must use indices >= 4096 and respect fp_val counts."""
    from types import SimpleNamespace

    import numpy as np

    from casmi.treecross.data import _mine_tanimoto_hard_decoys

    # Owner 0 has features ONLY at idx >= 4096 (5000: count=4, 6500: count=2)
    m0 = SimpleNamespace(
        rows=np.array([0], dtype=np.int64),
        fp_off=np.array([0, 2], dtype=np.int64),
        fp_idx=np.array([5000, 6500], dtype=np.int16),
        fp_val=np.array([4, 2], dtype=np.uint8),
    )
    # Decoy 0: matches idx 5000 with count=1 only (Ruzicka = 1 / 6 = 0.167)
    # Decoy 1: matches idx 5000 (count=4) and 6500 (count=2) exact (Ruzicka = 6 / 6 = 1.0)
    # Decoy 2: matches idx 5000 (count=3) and 6500 (count=1) (Ruzicka = 4 / 6 = 0.667)
    m1 = SimpleNamespace(
        rows=np.array([0, 1, 2], dtype=np.int64),
        fp_off=np.array([0, 1, 3, 5], dtype=np.int64),
        fp_idx=np.array([5000, 5000, 6500, 5000, 6500], dtype=np.int16),
        fp_val=np.array([1, 4, 2, 3, 1], dtype=np.uint8),
    )
    out = _mine_tanimoto_hard_decoys(
        m0,
        m1,
        n_corpus=1,
        grp_owner_off=np.array([0, 1], dtype=np.int64),
        grp_owners=np.array([0], dtype=np.int64),
        grp_decoy_off=np.array([0, 3], dtype=np.int64),
        grp_decoys=np.array([0, 1, 2], dtype=np.int64),
        so_owners=np.zeros(0, dtype=np.int64),
        so_decoy_off=np.zeros(1, dtype=np.int64),
        so_decoys=np.zeros(0, dtype=np.int64),
        k_hard=3,
    )
    assert out[0].tolist() == [1, 2, 0]


def test_ce_adj_formula_size_prior_exact_zero_singleton_bias() -> None:
    """TreeCross-v4.2: `-log(f_size)` in `ce_adj` gives exact 1/F formula prior & zero singleton gradient."""
    # Mixed slate with F=3 unequal formula sizes: f0 has s=1, f1 has s=2, f2 has s=5 (plus 1 invalid slot).
    # Under exchangeable formula prior P(formula f)=1/3 and uniform within-formula 1/s_f:
    #   P_true(slot 0) = 1/3
    #   P_true(slot 1..2) = 1/6 each
    #   P_true(slot 3..7) = 1/15 each
    C = 9
    cand_fid = torch.tensor([[0, 1, 1, 2, 2, 2, 2, 2, -1]], dtype=torch.long)
    cand_valid = torch.tensor([[True, True, True, True, True, True, True, True, False]], dtype=torch.bool)
    cand_hash = torch.arange(10, 10 + C, dtype=torch.long)[None, :]
    probs_true = [1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0] + [1.0 / 15.0] * 5

    def _expected_grad(use_prior: bool) -> tuple[torch.Tensor, torch.Tensor]:
        g_score = torch.zeros(C, dtype=torch.float64)
        g_poe = torch.zeros(C, dtype=torch.float64)
        for t_slot, p_t in enumerate(probs_true):
            score = torch.zeros((1, C), dtype=torch.float32, requires_grad=True)
            poe = torch.zeros((1, C), dtype=torch.float32, requires_grad=True)
            out = TreeCrossOut(
                score=score,
                poe_bias=poe,
                z_spec=torch.ones((1, 4)),
                z_mol=torch.ones((C, 4)),
                log_tau_bi=torch.tensor(1.0),
            )
            batch = {
                "cand_valid": cand_valid,
                "cand_mol": torch.arange(C)[None, :],
                "cand_hash": cand_hash,
                "truth_slot": torch.tensor([t_slot], dtype=torch.long),
                "truth_hash": torch.tensor([10 + t_slot], dtype=torch.long),
                "cand_formula_id": cand_fid,
            }
            lo = compute_treecross_loss(
                out,
                batch,
                u_groups=1,
                k_mem=1,
                ce_adj_formula_size_prior=use_prior,
                poe_weight=1.0,
                qce_weight=0.0,
                offdiag_gauge_weight=0.0,
                truth_gauge_weight=0.0,
                perm_var_weight=0.0,
                perm_pair_weight=0.0,
                perm_cov_weight=0.0,
                bi_weight=0.0,
                bi_perm_weight=0.0,
                xform_weight=0.0,
                yield_kl_weight=0.0,
                yield_quartet_weight=0.0,
                aux_peak_weight=0.0,
            )
            assert torch.isfinite(lo.total)
            lo.total.backward()
            assert score.grad is not None and poe.grad is not None
            g_score += p_t * score.grad[0].double()
            g_poe += p_t * poe.grad[0].double()
        return g_score, g_poe

    # Without the prior offset (v4.1): expected grad pushes singleton (slot 0) strongly UP (neg grad)
    # and large formula (slots 3..7) DOWN (pos grad)!
    gs_off, gp_off = _expected_grad(False)
    assert float(gs_off[0]) < -0.15, f"Expected negative singleton grad without prior, got {gs_off[0]:.4f}"
    assert float(gs_off[3:8].mean()) > 0.04, f"Expected positive large-formula grad without prior, got {gs_off[3:8].mean():.4f}"
    assert float(gp_off[0]) < -0.15

    # With `-log(f_size)` (v4.2): EXACT zero expected gradient for BOTH score and poe across EVERY slot!
    gs_on, gp_on = _expected_grad(True)
    assert float(gs_on.abs().max()) < 1e-6, f"Expected exact zero score grad with prior, got {gs_on.tolist()}"
    assert float(gp_on.abs().max()) < 1e-6, f"Expected exact zero poe grad with prior, got {gp_on.tolist()}"

    # Pure same-formula slate: prior offset is constant across eligible slots -> exact invariance!
    torch.manual_seed(99)
    score_sf = torch.randn((2, C), requires_grad=True)
    poe_sf = torch.randn((2, C), requires_grad=True)
    fid_sf = torch.zeros((2, C), dtype=torch.long)
    b_sf = {
        "cand_valid": cand_valid.expand(2, C),
        "cand_mol": torch.arange(2 * C).view(2, C),
        "cand_hash": torch.arange(2 * C).view(2, C),
        "truth_slot": torch.tensor([0, 3], dtype=torch.long),
        "truth_hash": torch.tensor([0, C + 3], dtype=torch.long),
        "cand_formula_id": fid_sf,
    }
    outs_sf = []
    for flag in (False, True):
        s_c = score_sf.detach().clone().requires_grad_(True)
        p_c = poe_sf.detach().clone().requires_grad_(True)
        lo = compute_treecross_loss(
            TreeCrossOut(score=s_c, poe_bias=p_c, z_spec=torch.ones((2, 4)), z_mol=torch.ones((2 * C, 4)), log_tau_bi=torch.tensor(1.0)),
            b_sf,
            u_groups=1,
            k_mem=1,
            ce_adj_formula_size_prior=flag,
            poe_weight=1.0,
            bi_weight=0.0,
            yield_kl_weight=0.0,
            yield_quartet_weight=0.0,
            aux_peak_weight=0.0,
        )
        lo.total.backward()
        outs_sf.append((lo.ce_match.item(), lo.poe_ce.item(), s_c.grad, p_c.grad))
    assert abs(outs_sf[0][0] - outs_sf[1][0]) < 1e-6
    assert abs(outs_sf[0][1] - outs_sf[1][1]) < 1e-6
    assert torch.allclose(outs_sf[0][2], outs_sf[1][2], atol=1e-6)
    assert torch.allclose(outs_sf[0][3], outs_sf[1][3], atol=1e-6)

    # Duplicate same_key slot excluded by `elig` must not distort `f_size`!
    b_dup = {
        "cand_valid": torch.tensor([[True, True, True, True]], dtype=torch.bool),
        "cand_mol": torch.arange(4)[None, :],
        "cand_hash": torch.tensor([[100, 100, 200, 201]], dtype=torch.long),  # slot 1 is duplicate of truth slot 0!
        "truth_slot": torch.tensor([0], dtype=torch.long),
        "truth_hash": torch.tensor([100], dtype=torch.long),
        "cand_formula_id": torch.tensor([[0, 0, 1, 1]], dtype=torch.long),  # elig f_sizes are [1, (masked), 2, 2]
    }
    s_dup = torch.zeros((1, 4), requires_grad=True)
    p_dup = torch.zeros((1, 4), requires_grad=True)
    lo_dup = compute_treecross_loss(
        TreeCrossOut(score=s_dup, poe_bias=p_dup, z_spec=torch.ones((1, 4)), z_mol=torch.ones((4, 4)), log_tau_bi=torch.tensor(1.0)),
        b_dup,
        u_groups=1,
        k_mem=1,
        ce_adj_formula_size_prior=True,
        poe_weight=1.0,
        bi_weight=0.0,
        yield_kl_weight=0.0,
        yield_quartet_weight=0.0,
        aux_peak_weight=0.0,
    )
    # With elig f_sizes [1, masked, 2, 2]: softmax(-log(f_size)) = [0.5, 0, 0.25, 0.25] -> CE = -log(0.5) = ln(2)
    assert abs(float(lo_dup.ce_match) - float(torch.log(torch.tensor(2.0)))) < 1e-6


