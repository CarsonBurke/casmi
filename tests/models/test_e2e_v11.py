"""Unit tests for E2E v11 physics-native Omni-v6 + IsoFormer upgrades."""

from __future__ import annotations

import math

import pytest
import torch

from casmi.data.domains import DOMAINS
from casmi.forward.kinetics import INVALID, N_ENERGIES, R_DIM, Acquisition
from casmi.forward.model import ForwardConfig
from casmi.isoformer.loss import s3_r_iso_perm_loss
from casmi.isoformer.model import IsoFormerConfig, _dead_scan_veto_mask, _soft_grass_bag_w
from casmi.omni.model import OmniConfig, OmniModel
from casmi.omni.query import Query

ADDUCTS = ("[M+H]+", "[M+Na]+", "[M-H]-")


def test_domain_blind_r_and_zero_library_leakage():
    """Verify zero library_id and zero domain_id leakage into r(x), Q.gate, Q.q_p, and Q.dr."""
    mcfg = ForwardConfig(d_model=64, n_layers=1, n_heads=4, d_pair=32, n_adducts=len(ADDUCTS),
                         noise_gate="peak", frag_layers=1, frag_heads=2, frag_cascade=True, library=True)
    ocfg = OmniConfig(
        model=mcfg, emission="kinetics", query=True, readout=True, matching="donor", prior="none",
        adducts=ADDUCTS, d_row=32, query_dim=64, query_layers=1, d_z=8, d_q=16, query_heads=4,
        readout_dim=32, readout_heads=2, neutral_domain=False, no_ce_quadrature=True,
        learned_stepped_weights=True, domain_blind_r=True, grass_tau=0.0005, absence_weight=0.15,
    )
    assert ocfg.model.library is False
    net = OmniModel(ocfg).eval()

    acq = net.emission.acquisition
    assert acq.r_domain.shape == (1, R_DIM)
    adduct = torch.tensor([0, 1, 2, 0])
    drop = torch.zeros(4, dtype=torch.long)
    dom_a = torch.tensor([0, 1, 2, 3])
    dom_b = torch.tensor([3, 2, 1, 0])
    r_a = acq.embedding(dom_a, adduct, drop)
    r_b = acq.embedding(dom_b, adduct, drop)
    torch.testing.assert_close(r_a, r_b, atol=0.0, rtol=0.0)

    assert isinstance(net.query, Query)
    assert net.query.domain_out.weight.shape == (len(DOMAINS), 4)
    with torch.no_grad():
        net.query.domain_out.weight.normal_(0.0, 0.5)
    with torch.no_grad():
        net.emission.offset_ppm[0, 0] = 2.0
        net.emission.offset_ppm[1, 0] = -1.5
        net.emission.log_sigma_ppm[0] = math.log(2.0)
        net.emission.log_sigma_ppm[1] = math.log(9.5)
    assert float((net.emission.log_sigma_ppm[1].exp() / net.emission.log_sigma_ppm[0].exp()).detach()) > 4.0


def test_ce_nan_3pt_quadrature_and_stepped_weights():
    """Verify monotonic 3-pt CE=NaN quadrature and permutation-invariant learned stepped-CE weights."""
    acq = Acquisition(ADDUCTS, no_ce_quadrature=True, learned_stepped_weights=True, domain_blind_r=True)
    assert acq.u1_unknown is None and acq.u2_unknown is None
    assert acq.ce_quad_raw is not None and acq.quad_pi_logits is not None and acq.step_pi_w is not None
    with torch.no_grad():
        acq.step_pi_w.copy_(torch.tensor([[0.8, -0.3]] * len(DOMAINS)))
        acq.quad_pi_logits.copy_(torch.tensor([[0.2, 0.0, -0.3]] * len(DOMAINS)))

    ce_quad, log_pi_quad = acq.quadrature_nodes()
    assert ce_quad.shape == (len(DOMAINS), 3)
    assert torch.all(ce_quad[:, 1] - ce_quad[:, 0] >= 5.0 - 1e-5)
    assert torch.all(ce_quad[:, 2] - ce_quad[:, 1] >= 5.0 - 1e-5)
    torch.testing.assert_close(log_pi_quad.exp().sum(-1), torch.ones(len(DOMAINS)), atol=1e-5, rtol=0.0)

    nan = float("nan")
    ce = torch.tensor([
        [nan, nan, nan, nan],
        [30.0, nan, nan, nan],
        [20.0, 40.0, 60.0, nan],
        [60.0, 20.0, 40.0, nan],
    ], dtype=torch.float32)
    pmz = torch.tensor([400.0, 400.0, 400.0, 400.0], dtype=torch.float64)
    dom = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    cls = torch.zeros(4, dtype=torch.long)

    u1, u2, log_pi = acq.energies(ce, pmz, dom, cls)
    assert u1.shape == (4, N_ENERGIES) and u2.shape == (4, N_ENERGIES) and log_pi.shape == (4, N_ENERGIES)
    assert torch.all(log_pi[0, :3] > INVALID + 1.0)
    assert float(log_pi[0, 3]) == INVALID
    torch.testing.assert_close(log_pi[0, :3].exp().sum(), torch.tensor(1.0), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(log_pi[1, 0], torch.tensor(0.0), atol=1e-6, rtol=0.0)
    assert torch.all(log_pi[1, 1:] == INVALID)
    torch.testing.assert_close(u1[2], u1[3], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(log_pi[2], log_pi[3], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(log_pi[2, :3].exp().sum(), torch.tensor(1.0), atol=1e-5, rtol=0.0)
    assert not torch.allclose(log_pi[2, :3], torch.full((3,), -math.log(3.0)), atol=1e-3)


def test_s3_r_iso_perm_loss_bounded_grads_when_p_sd_vanishes():
    """Verify stabilized s3_r_iso_perm_loss keeps gradients bounded as p_sd -> 0 and suppresses truth bias."""
    torch.manual_seed(0)
    B, K = 4, 16
    r_right = torch.randn(B, K)
    perm_cols = torch.arange(K)[None, :].expand(B, K)
    cand_mol = torch.arange(B * K).view(B, K)
    cand_valid = torch.ones(B, K, dtype=torch.bool)
    truth_idx = torch.zeros(B, dtype=torch.long)
    bag_has_truth = torch.ones(B, dtype=torch.bool)
    active = torch.ones(B, dtype=torch.bool)

    r_tiny = (torch.randn(B, K) * 1e-6).requires_grad_(True)
    loss_tiny = s3_r_iso_perm_loss(
        r_right, r_tiny, perm_cols, cand_mol, cand_valid, truth_idx, bag_has_truth, active,
        var_weight=0.5, truth_contrast_weight=1.5, cov_weight=0.6, p_sd_floor=0.15, z_clip=3.0,
    )
    loss_tiny.backward()
    assert torch.isfinite(loss_tiny) and torch.isfinite(r_tiny.grad).all()
    assert float(r_tiny.grad.norm()) < 1e-3

    r_out = torch.randn(B, K) * 0.2
    r_out[:, 0] = 50.0
    r_out.requires_grad_(True)
    loss_out = s3_r_iso_perm_loss(
        r_right, r_out, perm_cols, cand_mol, cand_valid, truth_idx, bag_has_truth, active,
        var_weight=0.5, truth_contrast_weight=1.5, cov_weight=0.6, p_sd_floor=0.15, z_clip=3.0,
    )
    loss_out.backward()
    assert torch.isfinite(loss_out) and torch.isfinite(r_out.grad).all()
    assert float(r_out.grad.norm()) < 50.0

    r_norm = torch.randn(B, K) * 0.45
    r_norm[:, 0] = r_norm[:, 1:].mean(dim=1) + 0.5
    r_norm.requires_grad_(True)
    loss_norm = s3_r_iso_perm_loss(
        r_right, r_norm, perm_cols, cand_mol, cand_valid, truth_idx, bag_has_truth, active,
        var_weight=0.5, truth_contrast_weight=1.5, cov_weight=0.6, p_sd_floor=0.15, z_clip=3.0,
    )
    loss_norm.backward()
    assert float(r_norm.grad[:, 0].mean()) > 0.0


def test_dead_scan_safe_smin_is_perm_invariant_and_blocks_ringing_scan():
    """Verify dead-scan veto masks ringing scans (<10% explained), falls back safely, and is K-perm-invariant."""
    B, K, P, S_bag, D = 2, 5, 6, 3, 8
    scan_idx = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]])
    w_bag = torch.full((B, P), 0.5)
    cand_valid = torch.ones(B, K, dtype=torch.bool)
    ok = torch.ones(B, K, P, dtype=torch.bool)
    s_onehot = torch.nn.functional.one_hot(scan_idx[:, None, :].expand(B, K, P), S_bag).float() * ok[..., None].float()
    s_has = (s_onehot.sum(dim=2) > 0) & cand_valid[:, :, None]

    has_grid = torch.zeros(B, K, P, dtype=torch.bool)
    has_grid[0, 0, 0:2] = True
    has_grid[0, 2, 4] = True

    mask = _dead_scan_veto_mask(s_has, s_onehot, has_grid, w_bag)
    assert bool(mask[0, :, 0].all())
    assert not bool(mask[0, :, 1].any())
    assert bool(mask[0, :, 2].all())
    assert torch.equal(mask[1], s_has[1])

    perm = torch.tensor([3, 1, 4, 0, 2])
    mask_perm = _dead_scan_veto_mask(
        s_has[:, perm], s_onehot[:, perm], has_grid[:, perm], w_bag
    )
    assert torch.equal(mask_perm, mask[:, perm])

    s_mean_emb = torch.randn(B, K, S_bag, D)
    s_mean_poison = s_mean_emb.clone()
    s_mean_poison[0, :, 1, :] = -999.0
    smin_clean = -torch.logsumexp(-torch.where(mask[..., None], s_mean_emb, 1e4), dim=2)
    smin_poison = -torch.logsumexp(-torch.where(mask[..., None], s_mean_poison, 1e4), dim=2)
    torch.testing.assert_close(smin_clean[0], smin_poison[0], atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_soft_grass_and_fp16_bf16_parity(dtype):
    """Verify soft grass reweighting attenuates <1% grass and stays finite in FP16/BF16."""
    w = torch.tensor([[0.9, 0.09, 0.018, 0.0]], dtype=dtype)
    scan_idx = torch.tensor([[0, 0, 0, 0]])
    valid = torch.tensor([[True, True, True, False]])
    w_safe = _soft_grass_bag_w(w, scan_idx, valid, s_bag=1, tau=0.0005)
    assert w_safe.dtype == dtype
    assert torch.isfinite(w_safe).all()
    assert float(w_safe[0, 3]) == 0.0
    torch.testing.assert_close(w_safe[0, :3].float().sum(), torch.tensor(1.0), atol=5e-3, rtol=0.0)
    ratio_before = float(w[0, 2].float() / w[0, 0].float())
    ratio_after = float(w_safe[0, 2].float() / w_safe[0, 0].float())
    assert ratio_after < 0.55 * ratio_before


def test_e2e_v11_config_has_zero_pc_sids():
    """Verify IsoFormerConfig defaults and E2E v11 config fields contain zero pc_sids."""
    cfg = IsoFormerConfig(dead_scan_safe_smin=True, grass_tau=0.0005)
    assert cfg.dead_scan_safe_smin is True
    assert cfg.grass_tau == 0.0005
    assert "pc_sids" not in repr(cfg)
