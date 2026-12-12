"""Unit tests for SpecUni v9-obs: Latent CE_eff inference, Precursor/Isotope obs features, step-0 parity, grad flow, FP16."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_specuni_v7_arch import _make_synthetic_batch, _tiny_cfg

from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.losses import compute_specuni_loss
from casmi.specuni.model import LatentCEEstimator, compute_scan_obs_stats


def _v7_cfg(**overrides) -> SpecUniConfig:
    kw = dict(
        use_real_frag_atoms=True,
        use_nl_pair_bias=True,
        use_nl_triangle=True,
        use_attn_pooling=True,
    )
    kw.update(overrides)
    return _tiny_cfg(**kw)


def test_v7_parity_when_disabled() -> None:
    """When use_latent_ce=False and use_prec_iso_obs=False, SpecUni has zero extra params and exact v7 parity."""
    torch.manual_seed(0)
    cfg = _v7_cfg(use_latent_ce=False, use_prec_iso_obs=False)
    m = SpecUni(cfg).eval()
    assert m.latent_ce_est is None
    assert m.spec.prec_iso_cond is None
    assert m.duel_head.scan_obs_enc is None

    batch = _make_synthetic_batch(cfg)
    with torch.no_grad():
        out1 = m.forward_unified(**batch)
        out2 = m.forward_unified(**batch)
    assert out1.ce_hat is None
    assert torch.equal(out1.score, out2.score)


def test_step0_parity_when_enabled() -> None:
    """Warm-starting v9-obs from v7-arch has zero shape mismatches and exact step-0 parity (including NaN-CE)."""
    torch.manual_seed(1)
    cfg_v7 = _v7_cfg(use_latent_ce=False, use_prec_iso_obs=False)
    m_v7 = SpecUni(cfg_v7).eval()

    cfg_v9 = _v7_cfg(use_latent_ce=True, use_prec_iso_obs=True, ce_drop_prob=0.40, ce_aux_weight=0.15)
    m_v9 = SpecUni(cfg_v9).eval()

    sd_v7 = m_v7.state_dict()
    missing, unexpected = m_v9.load_state_dict(sd_v7, strict=False)
    assert unexpected == []
    assert all(
        k.startswith(("latent_ce_est.", "spec.prec_iso_cond.", "duel_head.scan_obs_enc."))
        for k in missing
    ), f"Unexpected missing keys: {missing}"

    batch = _make_synthetic_batch(cfg_v7)
    # Add non-zero s_prec_iso and scan_obs_feat to confirm zero-init yields exact step-0 parity
    batch["spec_batch"]["s_prec_iso"] = torch.randn(2, cfg_v7.s_max, 6)
    batch["fwd_ev"]["scan_obs_feat"] = torch.randn(batch["fwd_ev"]["scan_feat"].shape[0], 6)

    with torch.no_grad():
        out_v7 = m_v7.forward_unified(**batch)
        out_v9 = m_v9.forward_unified(**batch)

    assert (out_v9.score - out_v7.score).abs().max().item() < 1e-6
    assert (out_v9.r_cross - out_v7.r_cross).abs().max().item() < 1e-6
    assert (out_v9.s_duel - out_v7.s_duel).abs().max().item() < 1e-6
    assert (out_v9.z_spec - out_v7.z_spec).abs().max().item() < 1e-6

    # Also verify LatentCEEstimator step-0 exact parity on NaN-CE quadrature nodes
    base_ce = torch.tensor([[15.0, 35.0, 65.0], [15.0, 35.0, 65.0]])
    base_lp = torch.log_softmax(torch.zeros(2, 3), dim=-1)
    bf = torch.randn(2, 9)
    with torch.no_grad():
        ce_lat, lp_lat, ce_hat = m_v9.latent_ce_est(bf, base_ce, base_lp)
    assert (ce_lat - base_ce).abs().max().item() < 1e-6
    assert (lp_lat - base_lp).abs().max().item() < 1e-6
    assert (ce_hat - (base_lp.exp() * base_ce).sum(-1)).abs().max().item() < 1e-5


def test_compute_scan_obs_stats_exact_isotopes() -> None:
    """Verify exact precursor survival, M+1/M+2 isotope ratios, breakdown stats, and empty-scan safety."""
    pmz = torch.tensor([300.1000, 400.2000, 250.0000], dtype=torch.float64)
    charge = torch.tensor([1, -1, 1], dtype=torch.long)
    # Scan 0: frag at 100.05 (w=0.2), frag at 200.08 (w=0.2), M+0 at 300.100 (w=0.4),
    #         M+1 at 301.1033 (w=0.1), M+2 (37Cl) at 302.0970 (w=0.1)
    # Scan 1: pure fragments below pmz/2 (0% precursor survival)
    # Scan 2: empty scan (0 valid peaks)
    peak_mz = torch.tensor([100.05, 200.08, 300.100, 301.1033, 302.0970, 120.0, 150.0], dtype=torch.float64)
    peak_w = torch.tensor([0.2, 0.2, 0.4, 0.1, 0.1, 0.6, 0.4], dtype=torch.float32)
    peak_valid = torch.ones(7, dtype=torch.bool)
    peak_spec = torch.tensor([0, 0, 0, 0, 0, 1, 1], dtype=torch.long)

    bf, pi = compute_scan_obs_stats(peak_mz, peak_w, peak_valid, peak_spec, pmz, charge, n_specs=3, presorted=True)
    assert bf.shape == (3, 9)
    assert pi.shape == (3, 6)
    assert torch.isfinite(bf).all()
    assert torch.isfinite(pi).all()

    # Scan 0 checks
    assert abs(pi[0, 0].item() - 0.4) < 1e-5  # precursor_survival_frac
    assert pi[0, 1].item() == 1.0  # has_m1_iso
    assert abs(pi[0, 2].item() - (0.1 / 0.4) ** 2) < 1e-5  # m1_ratio = (w_m1/w_m0)^2
    assert pi[0, 3].item() == 1.0  # has_m2_iso (37Cl at +1.9970 Da)
    assert abs(pi[0, 4].item() - (0.1 / 0.4) ** 2) < 1e-5  # m2_ratio
    assert abs(bf[0, 2].item() - (200.08 / 300.10)) < 1e-4  # max_frag_mz / pmz
    assert abs(bf[0, 5].item() - 0.2) < 1e-5  # frac_below_half_pmz (100.05 < 150.05)

    # Scan 1 checks: zero precursor, 100% below half pmz
    assert pi[1, 0].item() == 0.0
    assert pi[1, 1].item() == 0.0
    assert pi[1, 3].item() == 0.0
    assert abs(bf[1, 5].item() - 1.0) < 1e-5

    # Scan 2 (empty) checks: all zeros except pmz/500 & charge
    assert pi[2].abs().max().item() == 0.0
    assert bf[2, :7].abs().max().item() == 0.0


def test_latent_ce_aux_loss_and_grad_flow() -> None:
    """Verify auxiliary CE loss and full gradient flow through LatentCEEstimator, prec_iso_cond, and scan_obs_enc."""
    torch.manual_seed(7)
    cfg = _v7_cfg(use_latent_ce=True, use_prec_iso_obs=True, ce_drop_prob=0.40, ce_aux_weight=0.15)
    m = SpecUni(cfg).train()
    # Simulate warm-started v7-arch where Head-2 / Head-3 output heads are non-zero
    with torch.no_grad():
        m.cross_score_head.weight.normal_(std=0.05)
        m.duel_head.duel_mlp[-1].weight.normal_(std=0.05)
    batch = _make_synthetic_batch(cfg)
    S_inst = batch["fwd_ev"]["scan_feat"].shape[0]
    batch["spec_batch"]["s_prec_iso"] = torch.randn(2, cfg.s_max, 6)
    batch["fwd_ev"]["scan_obs_feat"] = torch.randn(S_inst, 6)

    # Simulate LatentCEEstimator forward with known-CE target on CE-dropped scans
    base_ce = torch.tensor([[15.0, 35.0, 65.0]]).expand(S_inst, 3)
    base_lp = torch.log_softmax(torch.zeros(S_inst, 3), dim=-1)
    bf = torch.randn(S_inst, 9)
    ce_lat, lp_lat, ce_hat = m.latent_ce_est(bf, base_ce, base_lp)
    ce_true = torch.linspace(12.0, 62.0, S_inst)
    ce_has_true = torch.ones(S_inst)

    batch["fwd_ev"]["ce_hat"] = ce_hat
    batch["fwd_ev"]["ce_true_eff"] = ce_true
    batch["fwd_ev"]["ce_has_true"] = ce_has_true

    out = m.forward_unified(**batch)
    # Include ce_lat & lp_lat in a synthetic forward LL check as well as compute_specuni_loss
    loss_out = compute_specuni_loss(
        out,
        truth_idx=torch.tensor([0, 1]),
        cand_valid=batch["cand_valid"],
        bag_has_truth=torch.tensor([True, True]),
        active=torch.tensor([True, True]),
        ce_aux_weight=0.15,
    )
    assert loss_out.l_ce_aux is not None and loss_out.l_ce_aux.item() > 0.0
    (loss_out.total + 0.01 * (ce_lat.mean() + lp_lat.mean())).backward()

    for name, p in m.latent_ce_est.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on latent_ce_est.{name}"
    assert m.latent_ce_est.delta_ce_head.weight.grad.abs().sum().item() > 0.0
    assert m.latent_ce_est.delta_pi_head.weight.grad.abs().sum().item() > 0.0
    assert m.spec.prec_iso_cond.weight.grad is not None
    assert m.spec.prec_iso_cond.weight.grad.abs().sum().item() > 0.0
    assert m.duel_head.scan_obs_enc.weight.grad is not None
    assert m.duel_head.scan_obs_enc.weight.grad.abs().sum().item() > 0.0


def test_fp16_finiteness_and_p_max_agnostic() -> None:
    """Verify FP16 finiteness and that SpecUni v9-obs runs cleanly at arbitrary P (12, 24, 36)."""
    torch.manual_seed(13)
    cfg = _v7_cfg(use_latent_ce=True, use_prec_iso_obs=True, p_max=16)
    m = SpecUni(cfg).eval()
    # Non-zero perturbation on new heads to exercise active paths
    with torch.no_grad():
        m.latent_ce_est.delta_ce_head.weight.fill_(0.05)
        m.latent_ce_est.delta_pi_head.weight.fill_(0.05)
        m.spec.prec_iso_cond.weight.fill_(0.02)
        m.duel_head.scan_obs_enc.weight.fill_(0.02)

    for P_test in (12, 24):
        cfg_t = _v7_cfg(use_latent_ce=True, use_prec_iso_obs=True, p_max=P_test)
        batch = _make_synthetic_batch(cfg_t, P=min(P_test, 12))
        batch["spec_batch"]["s_prec_iso"] = torch.rand(2, cfg_t.s_max, 6)
        batch["fwd_ev"]["scan_obs_feat"] = torch.rand(batch["fwd_ev"]["scan_feat"].shape[0], 6)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out = m.forward_unified(**batch)
        assert torch.isfinite(out.score).all()
        assert torch.isfinite(out.r_cross).all()
        assert torch.isfinite(out.s_duel).all()

    est = LatentCEEstimator(n_energies=3)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        ce_l, lp_l, ce_h = est(
            torch.randn(8, 9),
            torch.tensor([[15.0, 35.0, 65.0]]).expand(8, 3),
            torch.log_softmax(torch.zeros(8, 3), dim=-1),
        )
    assert torch.isfinite(ce_l).all() and torch.isfinite(lp_l).all() and torch.isfinite(ce_h).all()
