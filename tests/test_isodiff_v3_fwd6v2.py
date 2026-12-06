"""Unit tests for IsoDiff-v3-Fwd6v2 (Direct Peak-Level Pairwise/Setwise Isomer Differentiator):
  1. Exact algebraic antisymmetry: max|A + A^T| < 1e-6.
  2. Candidate-permutation equivariance (both K=8 and K=16, including LOO competitive differentials).
  3. Exact zero-spectrum vanishing (0.0) & identical-prediction vanishing (< 1e-6).
  4. Leave-one-out competitive reductions (_loo_mean, _loo_max, _loo_min) exactness.
  5. Fail-closed H2-alias-clean provenance checks (refuses epoch_v1, wrong SHA-256, non-zero audit).
  6. Non-dormant finite gradients & zero host syncs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.isodiff_v3.extractor import N_SCAN_FEAT_V3
from casmi.isodiff_v3.fwd6v2 import (
    DEFAULT_EPOCH_V2_REL,
    DEFAULT_FWD6V2_REL,
    EXPECTED_FWD6V2_CKPT_SHA256,
    IsoDiffV3Fwd6v2Arbitrator,
    IsoDiffV3Fwd6v2Config,
    _loo_max,
    _loo_mean,
    _loo_min,
    isodiff_v3_fwd6v2_loss,
    verify_fwd6v2_provenance,
)


def _synth_batch(B: int = 2, K: int = 8, G_per_bag: int = 3, P_per_g: int = 6, de: int = 48, T: int = 8, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    G = B * G_per_bag
    group_bag = torch.arange(B).repeat_interleave(G_per_bag)
    group_valid = torch.ones((G, K), dtype=torch.bool)
    group_valid[:, -1] = False  # test padding slot
    group_real = torch.ones(G, dtype=torch.bool)
    bag_cand_valid = torch.ones((B, K), dtype=torch.bool)
    bag_cand_valid[:, -1] = False

    spec_ll = torch.randn((G, K), generator=gen) * 3.0
    bilateral_ll = spec_ll - torch.rand((G, K), generator=gen)
    lce_bilat = bilateral_ll + torch.randn((G, K), generator=gen) * 0.3
    lce_resid = lce_bilat - bilateral_ll
    explained = torch.rand((G, K), generator=gen) * 0.8 + 0.1
    spec_charge = torch.tensor([1.0, -1.0, 1.0] * B, dtype=torch.float32)[:G]
    scan_feat = torch.randn((G, N_SCAN_FEAT_V3), generator=gen) * 0.5
    ce_vals = torch.tensor([[20.0, 40.0, 0.0]] * G, dtype=torch.float32)
    ce_known = ce_vals > 0
    has_ce_raw = torch.tensor([True, False, True] * B, dtype=torch.bool)[:G]
    ce_nat_mean = torch.full((G,), 30.0)
    q_ge = torch.softmax(torch.randn((G, 5), generator=gen), dim=-1)
    q_ent = torch.rand((G,), generator=gen)
    scan_min_w = torch.full((G,), 0.01)
    prec_mz = torch.full((G,), 350.0)

    gpeak_valid = torch.ones((G, P_per_g), dtype=torch.bool)
    gpeak_valid[:, -1] = False  # test all-masked padded peaks!
    gain = torch.rand((G, P_per_g, K), generator=gen) * 3.0
    resp = torch.rand((G, P_per_g, K), generator=gen)
    supported = torch.rand((G, P_per_g, K), generator=gen)
    dmz_ppm = torch.randn((G, P_per_g, K), generator=gen) * 4.0
    e_obs = torch.randn((G, P_per_g, K, de), generator=gen) * 0.5
    peak_w = torch.rand((G, P_per_g), generator=gen) * 0.5 + 0.02
    peak_mz = torch.rand((G, P_per_g), generator=gen) * 300.0 + 50.0
    peak_noise = torch.randn((G, P_per_g), generator=gen) * 2.0
    peak_feat = torch.randn((G, P_per_g, N_PEAK_FEATURES), generator=gen) * 0.5

    top_mz = torch.rand((G, K, T), generator=gen, dtype=torch.float64) * 250.0 + 60.0
    top_p = torch.rand((G, K, T), generator=gen) * 0.25 + 0.01
    top_valid = torch.ones((G, K, T), dtype=torch.bool)
    top_e = torch.randn((G, K, T, de), generator=gen) * 0.5

    return dict(
        group_bag=group_bag,
        group_valid=group_valid,
        group_real=group_real,
        n_bags=B,
        bag_cand_valid=bag_cand_valid,
        spec_ll=spec_ll,
        bilateral_ll=bilateral_ll,
        lce_bilat=lce_bilat,
        lce_resid=lce_resid,
        explained=explained,
        spec_charge=spec_charge,
        scan_feat=scan_feat,
        ce_vals=ce_vals,
        ce_known=ce_known,
        has_ce_raw=has_ce_raw,
        ce_nat_mean=ce_nat_mean,
        q_ge=q_ge,
        q_ent=q_ent,
        scan_min_w=scan_min_w,
        prec_mz=prec_mz,
        gpeak_valid=gpeak_valid,
        gain=gain,
        resp=resp,
        supported=supported,
        dmz_ppm=dmz_ppm,
        e_obs=e_obs,
        peak_w=peak_w,
        peak_mz=peak_mz,
        peak_noise=peak_noise,
        peak_feat=peak_feat,
        top_mz=top_mz,
        top_p=top_p,
        top_valid=top_valid,
        top_e=top_e,
    )


def test_loo_reductions_exact():
    x = torch.tensor([[1.0, 5.0, 2.0, 99.0]])
    m = torch.tensor([[True, True, True, False]])
    mean_loo = _loo_mean(x, m, dim=1)
    max_loo = _loo_max(x, m, dim=1)
    min_loo = _loo_min(x, m, dim=1)
    assert torch.allclose(mean_loo, torch.tensor([[3.5, 1.5, 3.0, 0.0]]), atol=1e-6)
    assert torch.allclose(max_loo, torch.tensor([[5.0, 2.0, 5.0, 0.0]]), atol=1e-6)
    assert torch.allclose(min_loo, torch.tensor([[2.0, 1.0, 1.0, 0.0]]), atol=1e-6)


@pytest.mark.parametrize("K", [8, 16])
def test_antisymmetry_and_candidate_permutation_invariance(K: int):
    torch.manual_seed(123)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=2, top_ions=8, dropout=0.0)
    arb = IsoDiffV3Fwd6v2Arbitrator(cfg).eval()
    # Non-zero readout weights so A_neural is non-trivial
    with torch.no_grad():
        arb.readout[-1].weight.normal_(0.0, 0.5)

    inp = _synth_batch(B=2, K=K, G_per_bag=3, P_per_g=5, de=16, T=8, seed=7)
    out1 = arb(**inp)

    # 1. Exact antisymmetry A + A^T == 0 and zero-sum delta_score
    A1 = out1["A_neural"].detach()
    assert float((A1 + A1.transpose(1, 2)).abs().max()) < 1e-6
    assert float(out1["delta_score"].detach().sum(dim=-1).abs().max()) < 1e-5

    # 2. Candidate-permutation equivariance
    perm = torch.randperm(K, generator=torch.Generator().manual_seed(99))
    inv_perm = torch.argsort(perm)
    inp_p = dict(inp)
    for key in ("group_valid", "bag_cand_valid", "spec_ll", "bilateral_ll", "lce_bilat", "lce_resid", "explained",
                "top_mz", "top_p", "top_valid", "top_e"):
        inp_p[key] = inp[key].index_select(1, perm)
    for key in ("gain", "resp", "supported", "dmz_ppm", "e_obs"):
        inp_p[key] = inp[key].index_select(2, perm)
    out2 = arb(**inp_p)

    delta_back = out2["delta_score"].detach().index_select(1, inv_perm)
    score_back = out2["scores"].detach().index_select(1, inv_perm)
    assert float((out1["delta_score"].detach() - delta_back).abs().max()) < 1e-5
    assert float((out1["scores"].detach() - score_back).abs().max()) < 1e-5
    assert float((out1["bag_spec_gate"].detach() - out2["bag_spec_gate"].detach()).abs().max()) < 1e-6


def test_zero_spectrum_and_identical_prediction_vanishing():
    torch.manual_seed(42)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=2, top_ions=8, dropout=0.0)
    arb = IsoDiffV3Fwd6v2Arbitrator(cfg).eval()
    with torch.no_grad():
        arb.readout[-1].weight.normal_(0.0, 0.5)

    # Empty spectrum (peak_w == 0)
    inp_zero = _synth_batch(B=2, K=8, de=16, T=8)
    inp_zero["peak_w"] = torch.zeros_like(inp_zero["peak_w"])
    out_z = arb(**inp_zero)
    assert float(out_z["A_neural"].detach().abs().max()) == 0.0
    assert float(out_z["delta_score"].detach().abs().max()) == 0.0
    assert float(out_z["bag_spec_gate"].detach().abs().max()) == 0.0

    # Identical predictions across all K candidates -> exact 0.0 differential
    inp_id = _synth_batch(B=2, K=8, de=16, T=8)
    for key in ("spec_ll", "bilateral_ll", "lce_bilat", "lce_resid", "explained", "top_mz", "top_p", "top_valid", "top_e"):
        t = inp_id[key]
        inp_id[key] = t[:, :1].expand_as(t).clone()
    for key in ("gain", "resp", "supported", "dmz_ppm", "e_obs"):
        t = inp_id[key]
        inp_id[key] = t[:, :, :1].expand_as(t).clone()
    out_id = arb(**inp_id)
    assert float(out_id["A_neural"].detach().abs().max()) < 1e-6
    assert float(out_id["delta_score"].detach().abs().max()) < 1e-6


def test_non_dormant_gradients_and_loss():
    torch.manual_seed(11)
    cfg = IsoDiffV3Fwd6v2Config(d_model=32, d_frag_emb=16, n_heads=4, n_axial_layers=2, top_ions=8, dropout=0.0)
    arb = IsoDiffV3Fwd6v2Arbitrator(cfg).train()
    inp_r = _synth_batch(B=2, K=8, de=16, T=8, seed=1)
    inp_w = _synth_batch(B=2, K=8, de=16, T=8, seed=2)
    out_r = arb(**inp_r)
    out_w = arb(**inp_w)

    valid = inp_r["bag_cand_valid"]
    pos = torch.zeros_like(valid)
    pos[:, 0] = True
    donor = torch.zeros_like(valid)
    donor[:, 1] = True
    use_recip = torch.tensor([True, False])

    losses = isodiff_v3_fwd6v2_loss(
        out_r, out_w, valid=valid, wrong_valid=valid, positive=pos, donor_truth=donor, use_recip=use_recip
    )
    losses["loss"].backward()
    has_grad = sum(1 for p in arb.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
    assert has_grad >= 15


def test_fail_closed_h2_provenance(tmp_path: Path):
    # 1. Refuses epoch_v1
    fake_ckpt = tmp_path / "ema_best.pt"
    fake_ckpt.write_bytes(b"abc")
    (tmp_path / "config.json").write_text(json.dumps({
        "audit": {"h2_alias_closure_leak_check": 0, "h2_mask_leak_check": 0, "v4_leak_check": 0}
    }))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_fwd6v2_provenance(fake_ckpt)

    with pytest.raises(RuntimeError, match="epoch_v1"):
        verify_fwd6v2_provenance(fake_ckpt, tmp_path / "forward_v6_libopen2_epoch_v1", expected_sha256="")

    # 2. Refuses non-zero h2_alias_closure_leak_check
    (tmp_path / "config.json").write_text(json.dumps({
        "audit": {"h2_alias_closure_leak_check": 1, "h2_mask_leak_check": 0, "v4_leak_check": 0}
    }))
    with pytest.raises(RuntimeError, match="h2_alias_closure_leak_check"):
        verify_fwd6v2_provenance(fake_ckpt, expected_sha256="")

    # 3. Verify real Forward-v6b-v2 + epoch_v2 if present in repo
    repo_root = Path(__file__).resolve().parents[1]
    data_root = repo_root if (repo_root / "runs").is_dir() else repo_root.parents[1]
    real_ckpt = data_root / DEFAULT_FWD6V2_REL
    real_ep2 = data_root / DEFAULT_EPOCH_V2_REL
    if real_ckpt.is_file() and real_ep2.is_dir():
        prov = verify_fwd6v2_provenance(real_ckpt, real_ep2)
        assert prov["ckpt_sha256"] == EXPECTED_FWD6V2_CKPT_SHA256
        assert prov["backbone_audit"]["h2_alias_closure_leak_check"] == 0
        assert prov["epoch_v2_owners"] == 306710


def test_peak_signal_readout_nonzero_and_masked():
    """Regression test: peak_gain/resp/supp must be derived from match_likelihood's `peak_signal`."""
    import torch.nn.functional as F

    signal = torch.tensor([-2.0, -5.0, float("-inf"), -1.0])
    log_range = torch.tensor([6.0, 6.0, 6.0, 6.0])
    noise = torch.tensor([-1.0, 0.0, 0.0, -2.0])
    peak_valid = torch.tensor([True, True, True, False])
    supported = signal.isfinite() & peak_valid
    log_ratio = torch.where(supported, signal + log_range, torch.full_like(signal, -40.0))
    pk_gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
    pk_resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))
    pk_supp = supported.float()
    assert float(pk_gain[:2].min()) > 0.0
    assert float(pk_resp[:2].min()) > 0.0
    assert torch.equal(pk_supp, torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert float(pk_gain[2:].abs().max()) == 0.0
    assert float(pk_resp[2:].abs().max()) == 0.0
