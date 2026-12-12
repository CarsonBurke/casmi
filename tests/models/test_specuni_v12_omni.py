"""Integration unit tests for SpecUni v12-omni (v7-arch + v9-obs + v10-graphformer + v11-grammarfree)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.losses import compute_specuni_loss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_specuni_v7_arch import _make_synthetic_batch, _tiny_cfg  # noqa: E402


def _v12_tiny_cfg(**overrides) -> SpecUniConfig:
    kw = dict(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_latent_ce=True,
        use_prec_iso_obs=True,
        ce_drop_prob=0.20,
        ce_aux_weight=0.15,
        use_mol_graphormer=True,
        mol_graphormer_layers=2,
        use_grammar_free_nl=True,
        grammar_free_dim=32,
        grammar_free_heads=4,
    )
    kw.update(overrides)
    return _tiny_cfg(**kw)


def _with_obs_feats(batch: dict, s_max: int) -> dict:
    b = dict(batch)
    b["spec_batch"] = dict(batch["spec_batch"])
    b["spec_batch"]["s_prec_iso"] = torch.randn(2, s_max, 6)
    b["fwd_ev"] = dict(batch["fwd_ev"])
    b["fwd_ev"]["scan_obs_feat"] = torch.randn(batch["fwd_ev"]["scan_feat"].shape[0], 6)
    return b


def test_v12_omni_step0_warm_start_parity() -> None:
    """Warm-starting v12-omni (all 4 flag groups) from a v7-arch model must be bit-exact at step 0."""
    torch.manual_seed(42)
    cfg_v7 = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
    )
    cfg_v12 = _v12_tiny_cfg(ce_drop_prob=0.0)
    m_v7 = SpecUni(cfg_v7).eval()
    m_v12 = SpecUni(cfg_v12).eval()

    missing, unexpected = m_v12.load_state_dict(m_v7.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) > 0
    allowed_prefixes = (
        "mol_graphormer.",
        "latent_ce_est.",
        "spec.prec_iso_cond.",
        "duel_head.scan_obs_enc.",
        "grammar_free_nl.",
    )
    assert all(k.startswith(allowed_prefixes) for k in missing), f"Unexpected missing keys: {missing}"

    batch = _with_obs_feats(_make_synthetic_batch(cfg_v7, B_q=2, C=4, P=12, S_scans=3, seed=17), cfg_v7.s_max)
    with torch.no_grad():
        out_v7 = m_v7.forward_unified(**batch)
        out_v12 = m_v12.forward_unified(**batch)

    assert float((out_v12.ll_fwd - out_v7.ll_fwd).abs().max()) == 0.0
    assert float((out_v12.h_cand - out_v7.h_cand).abs().max()) == 0.0
    assert float((out_v12.r_cross - out_v7.r_cross).abs().max()) == 0.0
    assert float((out_v12.s_duel - out_v7.s_duel).abs().max()) == 0.0
    assert float((out_v12.score - out_v7.score).abs().max()) == 0.0


def test_v12_omni_forward_rag_from_base_exact_with_r_gf() -> None:
    """forward_rag_from_base(..., library=None, r_gf=out.r_gf) must match forward_unified when alpha_gf != 0."""
    torch.manual_seed(7)
    cfg = _v12_tiny_cfg(ce_drop_prob=0.0)
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is not None
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.grammar_free_nl.alpha_gf.fill_(0.75)

    batch = _with_obs_feats(_make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=19), cfg.s_max)
    with torch.no_grad():
        out = m.forward_unified(**batch)
        assert out.r_gf is not None and float(out.r_gf.abs().max()) > 1e-4
        out_rag0 = m.forward_rag_from_base(
            h_base=out.h_base,
            qp=out.qp,
            w=batch["spec_batch"]["w"],
            peak_valid=batch["spec_batch"]["peak_valid"],
            cand_valid=batch["cand_valid"],
            cand_formula_id=batch["cand_formula_id"],
            ll_fwd=out.ll_fwd,
            ll_ion=out.ll_ion,
            s_duel=out.s_duel,
            explained_bag=out.explained_bag,
            unmatched_bag=out.unmatched_bag,
            bag_spec_gate=out.bag_spec_gate,
            library=None,
            r_rec=out.r_rec,
            r_gf=out.r_gf,
        )

    assert float((out_rag0.r_cross - out.r_cross).abs().max()) < 1e-6
    assert float((out_rag0.score - out.score).abs().max()) < 1e-6


def test_v12_omni_finite_gradients_all_4_groups() -> None:
    """Verify finite non-zero gradients flow into all 4 composed feature groups."""
    torch.manual_seed(11)
    cfg = _v12_tiny_cfg(ce_drop_prob=0.20, ce_aux_weight=0.15)
    m = SpecUni(cfg).train()
    assert m.mol_graphormer is not None and m.latent_ce_est is not None and m.grammar_free_nl is not None
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        for n, p in m.duel_head.named_parameters():
            if n.endswith(".weight") and float(p.abs().max()) == 0.0:
                p.normal_(std=0.05)
        for ly in m.mol_graphormer.layers:
            ly.out_proj.weight.normal_(std=0.05)
            ly.w3.weight.normal_(std=0.05)

    batch = _with_obs_feats(_make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=29), cfg.s_max)
    # Run mol_graphormer on synthetic molecule atom_states so its gradients are exercised in the unified graph
    mol_atoms_g = m.mol_graphormer(
        batch["mol_out"].atom_states,
        batch["mol_out"].atom_valid,
        batch["mol_bond_adj"],
        batch["mol_is_hetero"],
    )
    batch["mol_out"] = batch["mol_out"]._replace(atom_states=mol_atoms_g)

    # Run latent_ce_est and attach to fwd_ev so ce_aux_weight supervises it in compute_specuni_loss
    base_ce = torch.tensor([[15.0, 35.0, 65.0], [15.0, 35.0, 65.0]])
    base_lp = torch.log_softmax(torch.zeros(2, 3), dim=-1)
    bf = torch.randn(2, 9)
    _, _, ce_hat = m.latent_ce_est(bf, base_ce, base_lp)
    batch["fwd_ev"]["ce_hat"] = ce_hat
    batch["fwd_ev"]["ce_true_eff"] = torch.tensor([25.0, 50.0])
    batch["fwd_ev"]["ce_has_true"] = torch.tensor([1.0, 1.0])

    out = m.forward_unified(**batch)
    truth_idx = torch.tensor([0, 1], dtype=torch.long)
    bag_has_truth = torch.tensor([True, True], dtype=torch.bool)
    active = torch.tensor([True, True], dtype=torch.bool)
    loss_out = compute_specuni_loss(
        out,
        truth_idx=truth_idx,
        cand_valid=batch["cand_valid"],
        bag_has_truth=bag_has_truth,
        active=active,
        ce_aux_weight=cfg.ce_aux_weight,
    )
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()

    group_checks = {
        "v7_nl_bias": [p for n, p in m.named_parameters() if "nl_bias" in n and p.grad is not None],
        "v9_latent_ce_est": [p for n, p in m.named_parameters() if n.startswith("latent_ce_est.") and p.grad is not None],
        "v9_prec_iso_obs": [
            p for n, p in m.named_parameters()
            if ("scan_obs_enc" in n or "prec_iso_cond" in n) and p.grad is not None
        ],
        "v10_mol_graphormer": [p for n, p in m.named_parameters() if n.startswith("mol_graphormer.") and p.grad is not None],
        "v11_grammar_free_nl": [p for n, p in m.named_parameters() if n.startswith("grammar_free_nl.") and p.grad is not None],
    }
    for gname, plist in group_checks.items():
        assert len(plist) > 0, f"No gradients recorded for group {gname}"
        for p in plist:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {gname}"
        total_gnorm = sum(float(p.grad.abs().sum()) for p in plist)
        assert total_gnorm > 0.0, f"Zero total grad in {gname}"


def test_v12_omni_candidate_permutation_equivariance() -> None:
    """Permuting candidates must permute score, r_cross, s_duel, and h_cand identically."""
    torch.manual_seed(99)
    cfg = _v12_tiny_cfg(ce_drop_prob=0.0)
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is not None and m.mol_graphormer is not None
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.grammar_free_nl.gf_to_x.weight.normal_(std=0.05)
        m.grammar_free_nl.alpha_gf.fill_(0.5)
        for ly in m.mol_graphormer.layers:
            ly.out_proj.weight.normal_(std=0.05)
            ly.w3.weight.normal_(std=0.05)

    batch = _with_obs_feats(_make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=31), cfg.s_max)
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_perm = torch.argsort(perm)

    batch_p = dict(batch)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[1] == 4:
            batch_p[k] = v[:, perm]
    batch_p["inst_to_cand"] = inv_perm[batch["inst_to_cand"]]

    with torch.no_grad():
        out = m.forward_unified(**batch)
        out_p = m.forward_unified(**batch_p)

    assert float((out_p.r_cross - out.r_cross[:, perm]).abs().max()) < 1e-4
    assert float((out_p.s_duel - out.s_duel[:, perm]).abs().max()) < 1e-4
    assert float((out_p.ll_fwd - out.ll_fwd[:, perm]).abs().max()) < 1e-4
    assert float((out_p.score - out.score[:, perm]).abs().max()) < 1e-4
    assert float((out_p.h_cand - out.h_cand[:, perm]).abs().max()) < 1e-4


def test_v12_omni_fp16_bf16_finiteness() -> None:
    """All outputs remain finite under FP16/BF16 with all-NaN CE and padded candidates."""
    torch.manual_seed(123)
    cfg = _v12_tiny_cfg(ce_drop_prob=0.0)
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is not None and m.latent_ce_est is not None and m.mol_graphormer is not None
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.grammar_free_nl.gf_to_x.weight.normal_(std=0.05)
        m.grammar_free_nl.alpha_gf.fill_(0.5)

    batch = _with_obs_feats(_make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=41), cfg.s_max)
    batch["spec_batch"]["ce"] = torch.full_like(batch["spec_batch"]["ce"], float("nan"))
    batch["cand_valid"] = batch["cand_valid"].clone()
    batch["cand_valid"][:, 3] = False

    with torch.no_grad():
        for dt in (torch.bfloat16, torch.float16):
            with torch.autocast("cpu", dtype=dt, enabled=(dt == torch.bfloat16)):
                out = m.forward_unified(**batch)
            for name, t in (
                ("score", out.score),
                ("ll_fwd", out.ll_fwd),
                ("r_cross", out.r_cross),
                ("s_duel", out.s_duel),
                ("r_gf", out.r_gf),
            ):
                assert t is not None, f"{name} is None"
                assert torch.isfinite(t).all(), f"Non-finite {name} under {dt}"

            # Also check LatentCEEstimator (always FP32 weights under autocast) and MolGraphormer directly in dt
            with torch.autocast("cpu", dtype=dt, enabled=(dt == torch.bfloat16)):
                ce_lat, lp_lat, ce_hat = m.latent_ce_est(
                    torch.randn(2, 9, dtype=dt),
                    torch.tensor([[15.0, 35.0, 65.0], [15.0, 35.0, 65.0]], dtype=dt),
                    torch.log_softmax(torch.zeros(2, 3, dtype=dt), dim=-1),
                )
            assert torch.isfinite(ce_lat).all() and torch.isfinite(lp_lat).all() and torch.isfinite(ce_hat).all()
            g_out = m.mol_graphormer.to(dt)(
                batch["mol_out"].atom_states.to(dt),
                batch["mol_out"].atom_valid,
                batch["mol_bond_adj"],
                batch["mol_is_hetero"],
            )
            assert torch.isfinite(g_out).all()
        m.float()


def test_v13_gf_unexplained_only_masking_and_param_groups() -> None:
    """gf_unexplained_only=True zeroes delta_ll_gf on supported peaks and preserves gradients on unsupported peaks."""
    from casmi.specuni.losses import build_specuni_param_groups

    torch.manual_seed(55)
    cfg = _v12_tiny_cfg(ce_drop_prob=0.0, gf_unexplained_only=True)
    m = SpecUni(cfg).eval()
    assert m.grammar_free_nl is not None
    with torch.no_grad():
        m.grammar_free_nl.alpha_gf.fill_(1.0)
        m.grammar_free_nl.ll_head[-1].weight.normal_(std=0.2)

    B_q, C, P, A = 2, 4, 12, 10
    qp = torch.randn(B_q, P, cfg.d_spec)
    mz = torch.linspace(100.0, 400.0, P).unsqueeze(0).expand(B_q, P).clone()
    pmz = torch.full((B_q, P), 450.0)
    w = torch.ones(B_q, P)
    peak_valid = torch.ones(B_q, P, dtype=torch.bool)
    adduct = torch.zeros(B_q, P, dtype=torch.long)
    polarity = torch.ones(B_q, P, dtype=torch.long)
    ce = torch.full((B_q, P, 1), 35.0)
    mol_atoms = torch.randn(6, A, cfg.d_mol)
    mol_atom_valid = torch.ones(6, A, dtype=torch.bool)
    cand_mol = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=torch.long)
    cand_valid = torch.ones(B_q, C, dtype=torch.bool)

    # Case 1: All peaks 2-cut supported -> gf_ll_bag must be strictly zero
    supp_all = torch.ones(B_q, C, P)
    _, gf_ll_all = m.grammar_free_nl(
        qp=qp, mz=mz, pmz=pmz, w=w, peak_valid=peak_valid, adduct=adduct, polarity=polarity, ce=ce,
        mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, cand_mol=cand_mol, cand_valid=cand_valid,
        out_dtype=torch.float32, supported_mask=supp_all,
    )
    assert float(gf_ll_all.detach().abs().max()) == 0.0

    # Case 2: Half supported, half unsupported -> non-zero gf_ll_bag and finite non-zero gradients on ll_head
    supp_half = torch.zeros(B_q, C, P)
    supp_half[:, :, : P // 2] = 1.0
    m.zero_grad(set_to_none=True)
    _, gf_ll_half = m.grammar_free_nl(
        qp=qp, mz=mz, pmz=pmz, w=w, peak_valid=peak_valid, adduct=adduct, polarity=polarity, ce=ce,
        mol_atoms=mol_atoms, mol_atom_valid=mol_atom_valid, cand_mol=cand_mol, cand_valid=cand_valid,
        out_dtype=torch.float32, supported_mask=supp_half,
    )
    assert float(gf_ll_half.detach().abs().max()) > 1e-4
    gf_ll_half.square().sum().backward()
    assert m.grammar_free_nl.ll_head[-1].weight.grad is not None
    assert float(m.grammar_free_nl.ll_head[-1].weight.grad.abs().sum()) > 0.0

    # Case 3: Verify build_specuni_param_groups routes mol_graphormer & grammar_free_nl to 0.4x LR & wd=0.05
    groups = build_specuni_param_groups(
        m,
        base_lr=3e-4,
        reg_module_prefixes=("mol_graphormer.", "grammar_free_nl."),
        reg_lr_scale=0.4,
        reg_weight_decay=0.05,
        weight_decay=0.02,
    )
    reg_decay_g = [g for g in groups if abs(g["lr"] - 1.2e-4) < 1e-9 and abs(g["weight_decay"] - 0.05) < 1e-9]
    assert len(reg_decay_g) == 1
    reg_param_ids = {id(p) for p in reg_decay_g[0]["params"]}
    assert id(m.grammar_free_nl.gf_to_x.weight) in reg_param_ids
    assert m.mol_graphormer is not None and id(m.mol_graphormer.layers[0].out_proj.weight) in reg_param_ids


def test_v15_clean_ce_head1_only_dropout_and_no_prec_iso() -> None:
    """v15-clean-ce: Head-1-only LatentCE + gf_unexplained_only, no prec_iso_obs/MolGraphormer, spec_batch CE intact."""
    from casmi.specuni.data import _apply_spec_bag_ce_dropout

    torch.manual_seed(77)
    cfg = _v12_tiny_cfg(
        use_latent_ce=True,
        use_prec_iso_obs=False,
        use_mol_graphormer=False,
        use_grammar_free_nl=True,
        gf_unexplained_only=True,
        ce_drop_prob=0.20,
        ce_drop_head1_only=True,
        ce_aux_weight=0.15,
    )
    m = SpecUni(cfg).train()
    assert m.latent_ce_est is not None
    assert m.grammar_free_nl is not None
    assert m.mol_graphormer is None
    assert m.spec.prec_iso_cond is None
    assert m.duel_head.scan_obs_enc is None

    batch = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=79)
    sb = batch["spec_batch"]
    drop_u = torch.ones(8, dtype=torch.bool)
    bag_scans = torch.tensor([[0, 1, 2, 0], [3, 4, 5, 0]], dtype=torch.long)
    bag_s_valid = sb["s_valid"]

    # head1_only=True leaves spec_batch s_ce & ce untouched (no NaNs injected into MultiScanBagEncoder)
    sb_h1_only = _apply_spec_bag_ce_dropout(sb, drop_u, bag_scans, bag_s_valid, 8, head1_only=True)
    assert torch.equal(sb_h1_only["s_ce"].nan_to_num(-999.0), sb["s_ce"].nan_to_num(-999.0))
    assert torch.equal(sb_h1_only["ce"].nan_to_num(-999.0), sb["ce"].nan_to_num(-999.0))
    assert torch.isfinite(sb_h1_only["s_ce"][bag_s_valid][:, 0]).all()

    # head1_only=False (default compat) drops valid scans & peaks to NaN
    sb_both = _apply_spec_bag_ce_dropout(sb, drop_u, bag_scans, bag_s_valid, 8, head1_only=False)
    assert torch.isnan(sb_both["s_ce"][bag_s_valid]).all()
    assert torch.isnan(sb_both["ce"][sb["peak_valid"]]).all()

    # Forward + backward with Head-1 CE aux loss produces finite gradients
    base_ce = torch.tensor([[15.0, 35.0, 65.0], [15.0, 35.0, 65.0]])
    base_lp = torch.log_softmax(torch.zeros(2, 3), dim=-1)
    _, _, ce_hat = m.latent_ce_est(torch.randn(2, 9), base_ce, base_lp)
    batch["fwd_ev"]["ce_hat"] = ce_hat
    batch["fwd_ev"]["ce_true_eff"] = torch.tensor([25.0, 50.0])
    batch["fwd_ev"]["ce_has_true"] = torch.tensor([1.0, 1.0])

    out = m.forward_unified(**batch)
    assert out.r_gf is not None
    assert torch.isfinite(out.score).all()
    loss_out = compute_specuni_loss(
        out,
        truth_idx=torch.tensor([0, 1], dtype=torch.long),
        cand_valid=batch["cand_valid"],
        bag_has_truth=torch.tensor([True, True], dtype=torch.bool),
        active=torch.tensor([True, True], dtype=torch.bool),
        ce_aux_weight=cfg.ce_aux_weight,
    )
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()
    assert m.grammar_free_nl.gf_to_x.weight.grad is not None
    assert torch.isfinite(m.grammar_free_nl.gf_to_x.weight.grad).all()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.latent_ce_est.parameters())
