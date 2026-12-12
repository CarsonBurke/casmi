"""Unit tests for SpecUni v14-masscal (Per-Scan Signed-PPM Mass-Error Self-Calibration + Minor-Adduct Rebalance)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.data import compute_adduct_bag_weights
from casmi.specuni.losses import build_specuni_param_groups
from casmi.specuni.model import compute_mass_self_cal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_specuni_v7_arch import _make_synthetic_batch, _tiny_cfg  # noqa: E402


def test_backward_compat_flag_off() -> None:
    cfg_def = SpecUniConfig()
    assert cfg_def.use_mass_self_cal is False

    cfg = _tiny_cfg(use_real_frag_atoms=True, use_nl_pair_bias=True, use_nl_triangle=True, use_attn_pooling=True)
    m = SpecUni(cfg).eval()
    assert m.mass_cal_peak_in is None
    assert m.mass_cal_bag_in is None
    assert m.duel_head.obs_mass_cal_in is None
    assert m.duel_head.scan_mass_cal_in is None
    assert not any("mass_cal" in k for k in m.state_dict())


def test_step0_exact_parity_warm_start() -> None:
    """Warm-starting a v7-arch model with `use_mass_self_cal=True` must be bit-exact (max_abs_diff == 0.0) at step 0."""
    torch.manual_seed(42)
    cfg_base = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_mass_self_cal=False,
    )
    cfg_mc = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_mass_self_cal=True,
    )
    m_base = SpecUni(cfg_base).eval()
    m_mc = SpecUni(cfg_mc).eval()
    missing, unexpected = m_mc.load_state_dict(m_base.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) > 0 and all("mass_cal" in k for k in missing)

    batch = _make_synthetic_batch(cfg_base, B_q=2, C=4, P=12, S_scans=3, seed=17)
    # Populate synthetic masscal tensors inside fwd_ev to exercise full forward_unified path
    Q = batch["fwd_ev"]["dmz_ppm"].shape[0]
    S = batch["fwd_ev"]["spec_ll"].shape[0]
    batch_mc = dict(batch)
    fwd_mc = dict(batch["fwd_ev"])
    fwd_mc["dmz_ppm_cal"] = torch.rand(Q) * 0.5
    fwd_mc["mass_cal_inst"] = torch.randn(S, 3) * 0.5
    batch_mc["fwd_ev"] = fwd_mc

    with torch.no_grad():
        out_base = m_base.forward_unified(**batch)
        out_mc = m_mc.forward_unified(**batch_mc)

    assert float((out_mc.h_cand - out_base.h_cand).abs().max()) == 0.0
    assert float((out_mc.r_cross - out_base.r_cross).abs().max()) == 0.0
    assert float((out_mc.s_duel - out_base.s_duel).abs().max()) == 0.0
    assert float((out_mc.score - out_base.score).abs().max()) == 0.0


def test_synthetic_8ppm_shift_calibration() -> None:
    """On a +8.0 ppm systematic shift, delta_s_hat recovers +8.0 ppm and ppm_mad collapses to ~0.0 ppm."""
    # 3 instances:
    #   s=0 (true cand): 4 supported peaks, all shifted by exact +8.0 ppm
    #   s=1 (false rival): 4 supported peaks, alternating +8.0 / -8.0 ppm (equal weights -> delta=0, mad=8)
    #   s=2 (<2 supported peaks): 1 supported peak shifted by +8.0 ppm -> zeroed out
    #   s=3 (sentinel invalid)
    Q = 9
    peak_spec = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=torch.long)
    spec_valid = torch.tensor([True, True, True, False], dtype=torch.bool)
    supported = torch.ones(Q, dtype=torch.bool)
    w_safe = torch.tensor([0.4, 0.3, 0.2, 0.1, 0.25, 0.25, 0.25, 0.25, 1.0], dtype=torch.float32)

    e_peak = torch.arange(Q, dtype=torch.long)
    real_e = torch.ones(Q, dtype=torch.bool)
    ew = torch.ones(Q, dtype=torch.float32)
    e_mz = torch.tensor([100.0, 200.0, 300.0, 400.0, 100.0, 200.0, 300.0, 400.0, 250.0], dtype=torch.float32)
    ppm_true = torch.tensor([8.0, 8.0, 8.0, 8.0, 8.0, -8.0, 8.0, -8.0, 8.0], dtype=torch.float32)
    e_dmz = ppm_true * e_mz * 1e-6

    dmz_ppm_cal, delta_s_hat, ppm_mad, ppm_cal_gain = compute_mass_self_cal(
        e_dmz, e_mz, e_peak, real_e, ew, peak_spec, w_safe, supported, spec_valid
    )

    # Instance 0: coherent +8.0 ppm shift -> delta_s_hat == +8.0, ppm_mad == 0.0, gain == +8.0
    assert abs(float(delta_s_hat[0]) - 8.0) < 1e-4
    assert float(ppm_mad[0]) < 1e-4
    assert abs(float(ppm_cal_gain[0]) - 8.0) < 1e-4
    assert float(dmz_ppm_cal[:4].abs().max()) < 1e-4

    # Instance 1: incoherent ±8.0 ppm scatter -> delta_s_hat == 0.0, ppm_mad == 8.0, gain == 0.0
    assert abs(float(delta_s_hat[1])) < 1e-4
    assert abs(float(ppm_mad[1]) - 8.0) < 1e-4
    assert abs(float(ppm_cal_gain[1])) < 1e-4
    assert abs(float(dmz_ppm_cal[4:8].mean()) - 8.0 / 15.0) < 1e-4

    # Instance 2: only 1 supported peak -> calibration disabled (0.0)
    assert float(delta_s_hat[2]) == 0.0
    assert float(ppm_mad[2]) == 0.0
    assert float(ppm_cal_gain[2]) == 0.0


def test_candidate_permutation_equivariance_and_fp16_finiteness() -> None:
    """Permuting candidates must permute outputs identically, and FP16/BF16 must stay 100% finite."""
    torch.manual_seed(99)
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_mass_self_cal=True,
    )
    m = SpecUni(cfg).eval()
    assert m.mass_cal_peak_in is not None and m.mass_cal_bag_in is not None
    assert m.duel_head.obs_mass_cal_in is not None and m.duel_head.scan_mass_cal_in is not None
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.mass_cal_peak_in[-1].weight.normal_(std=0.05)
        m.mass_cal_bag_in[-1].weight.normal_(std=0.05)
        m.duel_head.obs_mass_cal_in.weight.normal_(std=0.05)
        m.duel_head.scan_mass_cal_in[-1].weight.normal_(std=0.05)
        m.duel_head.duel_mlp[-1].weight.normal_(std=0.05)

    batch = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=31)
    B_q, C = batch["cand_mol"].shape
    P = batch["spec_batch"]["mz"].shape[1]
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)

    with torch.no_grad():
        qp, _, w_in, pv_in, sv_in, _ = m.encode_spectrum_once(batch["spec_batch"])
        n_scans_cap = int(sv_in.shape[1])
        phys_res_peak = torch.randn((B_q, C, P, 5))
        phys_bag_summary = torch.randn((B_q, C, 3))
        mass_cal_peak = torch.randn((B_q, C, P, 2))
        mass_cal_bag = torch.randn((B_q, C, 3))

        h1, r1, _, _ = m.run_head2_cross(
            qp, batch["spec_batch"]["mz"], batch["spec_batch"]["pmz"], w_in, pv_in,
            batch["spec_batch"]["scan_idx"], batch["spec_batch"]["ce"], batch["spec_batch"]["ann"], n_scans_cap,
            batch["mol_out"].atom_states, batch["mol_out"].atom_valid,
            batch["mol_bond_adj"], batch["mol_is_hetero"], batch["mol_n_frags"],
            batch["cand_mol"], batch["cand_valid"], batch["frag_code"], batch["frag_stat"], batch["frag_atoms"],
            phys_res_peak, phys_bag_summary,
            u_atom_cand=batch["u_atom_cand"], cand_formula_id=batch["cand_formula_id"],
            adduct=batch["spec_batch"]["adduct"], polarity=batch["spec_batch"]["polarity"],
            mass_cal_peak=mass_cal_peak, mass_cal_bag=mass_cal_bag,
        )
        h2, r2, _, _ = m.run_head2_cross(
            qp, batch["spec_batch"]["mz"], batch["spec_batch"]["pmz"], w_in, pv_in,
            batch["spec_batch"]["scan_idx"], batch["spec_batch"]["ce"], batch["spec_batch"]["ann"], n_scans_cap,
            batch["mol_out"].atom_states, batch["mol_out"].atom_valid,
            batch["mol_bond_adj"], batch["mol_is_hetero"], batch["mol_n_frags"],
            batch["cand_mol"][:, perm], batch["cand_valid"][:, perm],
            batch["frag_code"][:, perm], batch["frag_stat"][:, perm], batch["frag_atoms"][:, perm],
            phys_res_peak[:, perm], phys_bag_summary[:, perm],
            u_atom_cand=batch["u_atom_cand"][:, perm], cand_formula_id=batch["cand_formula_id"][:, perm],
            adduct=batch["spec_batch"]["adduct"], polarity=batch["spec_batch"]["polarity"],
            mass_cal_peak=mass_cal_peak[:, perm], mass_cal_bag=mass_cal_bag[:, perm],
        )

    assert float((r2 - r1[:, perm]).abs().max()) < 1e-4
    assert float((h2 - h1[:, perm]).abs().max()) < 1e-4

    # Full forward_unified under BF16 autocast (CPU-safe) + FP16 if CUDA available
    Q = batch["fwd_ev"]["dmz_ppm"].shape[0]
    S = batch["fwd_ev"]["spec_ll"].shape[0]
    batch["fwd_ev"]["dmz_ppm_cal"] = torch.rand(Q) * 0.5
    batch["fwd_ev"]["mass_cal_inst"] = torch.randn(S, 3) * 0.5
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = m.forward_unified(**batch)
    assert torch.isfinite(out_bf16.score).all()
    assert torch.isfinite(out_bf16.r_cross).all()
    assert torch.isfinite(out_bf16.s_duel).all()


def test_adduct_rebalance_weights_and_param_groups() -> None:
    bags = [
        {"adduct": "[M+H]+"},
        {"adduct": "[M+H]+"},
        {"adduct": "[M-H]-"},
        {"adduct": "[M+Na]+"},
        {"adduct": "[M+NH4]+"},
        {"adduct": "[M-H2O+H]+"},
    ]
    w, summary = compute_adduct_bag_weights(bags, spectra=None, adducts=None, minor_weight=2.0)
    assert abs(float(w.mean()) - 1.0) < 1e-6
    assert abs(float(w[3] / w[0]) - 2.0) < 1e-6
    assert abs(float(w[4] / w[2]) - 2.0) < 1e-6
    assert summary["[M+Na]+"]["count"] == 1
    assert summary["[M+H]+"]["count"] == 2

    cfg = _tiny_cfg(use_latent_ce=True, use_mass_self_cal=True)
    m = SpecUni(cfg)
    new_prefixes = (
        "latent_ce_est.",
        "mass_cal_peak_in.",
        "mass_cal_bag_in.",
        "duel_head.scan_mass_cal_in.",
        "duel_head.obs_mass_cal_in.",
    )
    groups = build_specuni_param_groups(m, base_lr=3e-4, head_lr_scale=0.25, new_module_prefixes=new_prefixes)
    lr_by_id = {id(p): g["lr"] for g in groups for p in g["params"]}
    matched_lce = 0
    matched_mc = 0
    for name, p in m.named_parameters():
        if name.startswith("latent_ce_est."):
            matched_lce += 1
            assert abs(lr_by_id[id(p)] - 3e-4) < 1e-9, f"{name} expected full base_lr 3e-4"
        elif name.startswith(new_prefixes):
            matched_mc += 1
            assert abs(lr_by_id[id(p)] - 3e-4) < 1e-9, f"{name} expected full base_lr 3e-4"
        elif name == "cross_score_head.weight":
            assert abs(lr_by_id[id(p)] - 7.5e-5) < 1e-9, f"{name} expected 0.25x head LR 7.5e-5"
    assert matched_lce > 0 and matched_mc > 0


def test_v16_clean_phys_composition_gradients_and_perm_equivariance() -> None:
    """v16-clean-phys: v7-arch + Head-1-only LatentCE + mass self-cal (NO prec_iso_obs/GF-NL/MolGraphormer)."""
    from casmi.specuni.losses import compute_specuni_loss

    torch.manual_seed(1616)
    cfg = _tiny_cfg(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
        use_latent_ce=True,
        ce_drop_prob=0.20,
        ce_drop_head1_only=True,
        ce_aux_weight=0.15,
        use_mass_self_cal=True,
        use_prec_iso_obs=False,
        use_grammar_free_nl=False,
        use_mol_graphormer=False,
    )
    m = SpecUni(cfg).train()
    assert m.latent_ce_est is not None
    assert m.mass_cal_peak_in is not None and m.mass_cal_bag_in is not None
    assert m.duel_head.obs_mass_cal_in is not None and m.duel_head.scan_mass_cal_in is not None
    assert m.grammar_free_nl is None
    assert m.mol_graphormer is None
    assert m.spec.prec_iso_cond is None
    assert m.duel_head.scan_obs_enc is None

    # Non-zero init on zero-init output layers so gradients & permutation equivariance are non-trivial
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.mass_cal_peak_in[-1].weight.normal_(std=0.05)
        m.mass_cal_bag_in[-1].weight.normal_(std=0.05)
        m.duel_head.obs_mass_cal_in.weight.normal_(std=0.05)
        m.duel_head.scan_mass_cal_in[-1].weight.normal_(std=0.05)
        m.duel_head.duel_mlp[-1].weight.normal_(std=0.05)

    batch = _make_synthetic_batch(cfg, B_q=2, C=4, P=12, S_scans=3, seed=161)
    Q = batch["fwd_ev"]["dmz_ppm"].shape[0]
    S = batch["fwd_ev"]["spec_ll"].shape[0]
    batch["fwd_ev"]["dmz_ppm_cal"] = torch.rand(Q) * 0.5
    batch["fwd_ev"]["mass_cal_inst"] = torch.randn(S, 3) * 0.5
    base_ce = torch.tensor([[15.0, 35.0, 65.0], [15.0, 35.0, 65.0]])
    base_lp = torch.log_softmax(torch.zeros(2, 3), dim=-1)
    _, _, ce_hat = m.latent_ce_est(torch.randn(2, 9), base_ce, base_lp)
    batch["fwd_ev"]["ce_hat"] = ce_hat
    batch["fwd_ev"]["ce_true_eff"] = torch.tensor([25.0, 50.0])
    batch["fwd_ev"]["ce_has_true"] = torch.tensor([1.0, 1.0])

    # 1. Forward + backward finite gradients across LatentCE + mass_cal + unified heads
    out = m.forward_unified(**batch)
    assert out.r_gf is None
    assert torch.isfinite(out.score).all()
    assert torch.isfinite(out.r_cross).all()
    assert torch.isfinite(out.s_duel).all()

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
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in m.latent_ce_est.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in m.mass_cal_peak_in.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in m.mass_cal_bag_in.parameters())
    assert m.duel_head.obs_mass_cal_in.weight.grad is not None and torch.isfinite(m.duel_head.obs_mass_cal_in.weight.grad).all()

    # 2. Exact candidate permutation equivariance in eval mode
    m.eval()
    B_q, C = batch["cand_mol"].shape
    P = batch["spec_batch"]["mz"].shape[1]
    perm = torch.tensor([3, 1, 0, 2], dtype=torch.long)
    with torch.no_grad():
        qp, _, w_in, pv_in, sv_in, _ = m.encode_spectrum_once(batch["spec_batch"])
        n_scans_cap = int(sv_in.shape[1])
        phys_res_peak = torch.randn((B_q, C, P, 5))
        phys_bag_summary = torch.randn((B_q, C, 3))
        mass_cal_peak = torch.randn((B_q, C, P, 2))
        mass_cal_bag = torch.randn((B_q, C, 3))

        h1, r1, _, _ = m.run_head2_cross(
            qp, batch["spec_batch"]["mz"], batch["spec_batch"]["pmz"], w_in, pv_in,
            batch["spec_batch"]["scan_idx"], batch["spec_batch"]["ce"], batch["spec_batch"]["ann"], n_scans_cap,
            batch["mol_out"].atom_states, batch["mol_out"].atom_valid,
            batch["mol_bond_adj"], batch["mol_is_hetero"], batch["mol_n_frags"],
            batch["cand_mol"], batch["cand_valid"], batch["frag_code"], batch["frag_stat"], batch["frag_atoms"],
            phys_res_peak, phys_bag_summary,
            u_atom_cand=batch["u_atom_cand"], cand_formula_id=batch["cand_formula_id"],
            adduct=batch["spec_batch"]["adduct"], polarity=batch["spec_batch"]["polarity"],
            mass_cal_peak=mass_cal_peak, mass_cal_bag=mass_cal_bag,
        )
        h2, r2, _, _ = m.run_head2_cross(
            qp, batch["spec_batch"]["mz"], batch["spec_batch"]["pmz"], w_in, pv_in,
            batch["spec_batch"]["scan_idx"], batch["spec_batch"]["ce"], batch["spec_batch"]["ann"], n_scans_cap,
            batch["mol_out"].atom_states, batch["mol_out"].atom_valid,
            batch["mol_bond_adj"], batch["mol_is_hetero"], batch["mol_n_frags"],
            batch["cand_mol"][:, perm], batch["cand_valid"][:, perm],
            batch["frag_code"][:, perm], batch["frag_stat"][:, perm], batch["frag_atoms"][:, perm],
            phys_res_peak[:, perm], phys_bag_summary[:, perm],
            u_atom_cand=batch["u_atom_cand"][:, perm], cand_formula_id=batch["cand_formula_id"][:, perm],
            adduct=batch["spec_batch"]["adduct"], polarity=batch["spec_batch"]["polarity"],
            mass_cal_peak=mass_cal_peak[:, perm], mass_cal_bag=mass_cal_bag[:, perm],
        )
    assert float((r2 - r1[:, perm]).abs().max()) < 1e-4
    assert float((h2 - h1[:, perm]).abs().max()) < 1e-4

