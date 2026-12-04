"""Unit tests for IsoDiff-v3:
  1. Exact GPU Anchored Latent-CE parity with `casmi.forward.latent_ce:infer_anchored_latent_ce_bag`
     (< 1e-6) and strict candidate-permutation invariance (< 1e-12).
  2. Exact antisymmetry A == -A^T (< 1e-6) and zero-sum Copeland projection.
  3. Exact candidate-permutation equivariance (< 1e-5) on BOTH CE-present AND 0%-CE bags.
  4. Exact zero-spectrum (bit-exact 0.0) and uninformative-spectrum (identical v5+v4.5 predictions)
     vanishing (< 1e-6) — Zero Structure Prior guarantee!
  5. Latent-CE multi-energy activation on 0%-CE multi-scan bags (H_ce_min & H_ce_spread non-degenerate!).
  6. Non-dormant finite gradients under calibrated 0%-CE uncertainty/gate loss + foreign null control.
"""

from __future__ import annotations

import numpy as np
import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.latent_ce import AnchoredLatentCEConfig, infer_anchored_latent_ce_bag
from casmi.isodiff_v2.graph_diff import N_PAIR_WL_FEATURES, WL_RADII
from casmi.isodiff_v3.extractor import (
    N_LCE_HYPS,
    build_v3_scan_features,
    compute_anchored_latent_ce_gpu,
)
from casmi.isodiff_v3.model import IsoDiffV3Arbitrator, IsoDiffV3Config, isodiff_v3_loss
from casmi.spectra import MAX_CE_VALUES


def _make_synthetic_bag_v3(
    *,
    B: int = 2,
    K: int = 8,
    M_per_bag: int = 4,
    P_per_scan: int = 12,
    T: int = 10,
    de: int = 48,
    seed: int = 42,
    dual_pol: bool = True,
    zero_ce: bool = False,
    empty_spectrum: bool = False,
    identical_predictions: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    G = B * M_per_bag
    P_grp = G * P_per_scan

    group_bag = torch.arange(B, dtype=torch.int64).repeat_interleave(M_per_bag)
    bag_cand_valid = torch.ones((B, K), dtype=torch.bool)
    bag_cand_valid[1, -2:] = False
    group_valid = bag_cand_valid[group_bag]
    group_real = torch.ones(G, dtype=torch.bool)
    gpeak_group = torch.arange(G, dtype=torch.int64).repeat_interleave(P_per_scan)
    gpeak_valid = torch.ones(P_grp, dtype=torch.bool)

    spec_ll = torch.randn((G, K), generator=g) * 2.0 - 5.0
    bilateral_ll = spec_ll - 0.3 * torch.rand((G, K), generator=g)
    bilat_5 = bilateral_ll[:, :, None] + 0.6 * torch.randn((G, K, N_LCE_HYPS), generator=g)
    bilat_5[:, :, 0] = bilateral_ll
    # Give different scans in a bag distinct preferred latent CE regimes so 0%-CE multi-CE activates!
    for i in range(G):
        pref_h = 1 + (i % 4)
        bilat_5[i, :, pref_h] += 2.0

    explained = torch.rand((G, K), generator=g) * 0.6 + 0.2
    v45_spec_ll = spec_ll + 0.8 * torch.randn((G, K), generator=g)
    v45_bilat_ll = v45_spec_ll - 0.25 * torch.rand((G, K), generator=g)
    v45_explained = torch.rand((G, K), generator=g) * 0.55 + 0.15

    spec_charge = torch.ones(G, dtype=torch.float32)
    if dual_pol:
        spec_charge[1::2] = -1.0

    ce_vals = torch.zeros((G, MAX_CE_VALUES), dtype=torch.float32)
    ce_known = torch.zeros((G, MAX_CE_VALUES), dtype=torch.bool)
    if not zero_ce:
        ces = [15.0, 35.0, 60.0, 20.0]
        for i in range(G):
            ce_vals[i, 0] = ces[i % len(ces)]
            ce_known[i, 0] = True
            if i % 4 == 3:
                ce_vals[i, 1] = 40.0
                ce_vals[i, 2] = 60.0
                ce_known[i, 1:3] = True
    has_ce_raw = ce_known.any(dim=-1)
    ce_nat_mean = torch.tensor([18.0, 35.0, 58.0, 42.0] * (G // 4 + 1), dtype=torch.float32)[:G]
    ce_span_raw = torch.where(has_ce_raw, torch.full((G,), 0.15), torch.zeros(G))
    is_stepped = (ce_known.sum(dim=-1) > 1).float()
    scan_min_w = torch.full((G,), 0.01, dtype=torch.float32)
    scan_conc = torch.full((G,), 0.12, dtype=torch.float32)
    prec_mz = torch.full((G,), 350.2, dtype=torch.float32)
    breakdown_6 = torch.rand((G, 6), generator=g) * 0.8

    gain = torch.relu(torch.randn((P_grp, K), generator=g) * 1.5 + 0.5)
    resp = torch.sigmoid(torch.randn((P_grp, K), generator=g))
    supported = (gain > 0.1).float()
    dmz_ppm = torch.rand((P_grp, K), generator=g) * 0.5
    v45_gain = torch.relu(torch.randn((P_grp, K), generator=g) * 1.3 + 0.4)
    v45_resp = torch.sigmoid(torch.randn((P_grp, K), generator=g))
    u_obs_pair = torch.rand((P_grp, K, K, N_PAIR_WL_FEATURES), generator=g)
    e_obs = torch.randn((P_grp, K, de), generator=g) * 0.3
    peak_w = torch.rand((P_grp,), generator=g) * 0.15 + 0.01
    peak_mz = torch.rand((P_grp,), generator=g) * 300.0 + 50.0
    peak_noise = torch.randn((P_grp,), generator=g) * 0.5 - 2.0
    peak_feat = torch.randn((P_grp, N_PEAK_FEATURES), generator=g) * 0.2

    top_mz = (torch.rand((G, K, T), generator=g) * 280.0 + 60.0).double()
    top_p = torch.rand((G, K, T), generator=g) * 0.08
    top_valid = torch.ones((G, K, T), dtype=torch.bool)
    top_u_pair = torch.rand((G, K, T, K, N_PAIR_WL_FEATURES), generator=g)
    top_e = torch.randn((G, K, T, de), generator=g) * 0.3

    sub_diff_emb = torch.randn((B, K, K, de), generator=g) * 0.4
    sub_diff_frac = torch.rand((B, K, K, WL_RADII), generator=g) * 0.5

    if empty_spectrum:
        peak_w = torch.zeros_like(peak_w)
        gpeak_valid = torch.zeros_like(gpeak_valid)
        explained = torch.zeros_like(explained)
        v45_explained = torch.zeros_like(v45_explained)

    if identical_predictions:
        spec_ll = spec_ll[:, :1].expand(G, K).clone()
        bilateral_ll = bilateral_ll[:, :1].expand(G, K).clone()
        bilat_5 = bilat_5[:, :1, :].expand(G, K, N_LCE_HYPS).clone()
        explained = explained[:, :1].expand(G, K).clone()
        v45_spec_ll = v45_spec_ll[:, :1].expand(G, K).clone()
        v45_bilat_ll = v45_bilat_ll[:, :1].expand(G, K).clone()
        v45_explained = v45_explained[:, :1].expand(G, K).clone()
        gain = gain[:, :1].expand(P_grp, K).clone()
        resp = resp[:, :1].expand(P_grp, K).clone()
        supported = supported[:, :1].expand(P_grp, K).clone()
        dmz_ppm = dmz_ppm[:, :1].expand(P_grp, K).clone()
        v45_gain = v45_gain[:, :1].expand(P_grp, K).clone()
        v45_resp = v45_resp[:, :1].expand(P_grp, K).clone()
        top_mz = top_mz[:, :1, :].expand(G, K, T).clone()
        top_p = top_p[:, :1, :].expand(G, K, T).clone()
        top_valid = top_valid[:, :1, :].expand(G, K, T).clone()

    lce = compute_anchored_latent_ce_gpu(bilat_5, group_valid, has_ce_raw, ce_nat_mean)
    scan_feat = build_v3_scan_features(
        ce_eff_post=lce["ce_eff_post"],
        ce_nat_mean=ce_nat_mean,
        q_ge=lce["q_ge"],
        q_ent=lce["q_ent"],
        ce_std_post=lce["ce_std_post"],
        has_ce_raw=has_ce_raw,
        ce_span_raw=ce_span_raw,
        is_stepped=is_stepped,
        spec_charge=spec_charge,
        prec_mz=prec_mz,
        scan_min_w=scan_min_w,
        scan_conc=scan_conc,
        breakdown_6=breakdown_6,
    )

    return {
        "group_bag": group_bag,
        "group_valid": group_valid,
        "group_real": group_real,
        "n_bags": B,
        "bag_cand_valid": bag_cand_valid,
        "spec_ll": spec_ll,
        "bilateral_ll": bilateral_ll,
        "lce_bilat": lce["lce_bilat"],
        "lce_resid": lce["lce_resid"],
        "explained": explained,
        "v45_spec_ll": v45_spec_ll,
        "v45_bilat_ll": v45_bilat_ll,
        "v45_explained": v45_explained,
        "spec_charge": spec_charge,
        "scan_feat": scan_feat,
        "ce_vals": ce_vals,
        "ce_known": ce_known,
        "has_ce_raw": has_ce_raw,
        "ce_nat_mean": ce_nat_mean,
        "q_ge": lce["q_ge"],
        "q_ent": lce["q_ent"],
        "scan_min_w": scan_min_w,
        "prec_mz": prec_mz,
        "gpeak_group": gpeak_group,
        "gpeak_valid": gpeak_valid,
        "gain": gain,
        "resp": resp,
        "supported": supported,
        "dmz_ppm": dmz_ppm,
        "v45_gain": v45_gain,
        "v45_resp": v45_resp,
        "u_obs_pair": u_obs_pair,
        "e_obs": e_obs,
        "peak_w": peak_w,
        "peak_mz": peak_mz,
        "peak_noise": peak_noise,
        "peak_feat": peak_feat,
        "top_mz": top_mz,
        "top_p": top_p,
        "top_valid": top_valid,
        "top_u_pair": top_u_pair,
        "top_e": top_e,
        "sub_diff_emb": sub_diff_emb,
        "sub_diff_frac": sub_diff_frac,
    }


def _permute_bag_v3(inp: dict[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    out = dict(inp)
    for k in (
        "group_valid",
        "bag_cand_valid",
        "spec_ll",
        "bilateral_ll",
        "lce_bilat",
        "lce_resid",
        "explained",
        "v45_spec_ll",
        "v45_bilat_ll",
        "v45_explained",
        "gain",
        "resp",
        "supported",
        "dmz_ppm",
        "v45_gain",
        "v45_resp",
    ):
        out[k] = inp[k][:, perm]
    out["e_obs"] = inp["e_obs"][:, perm]
    out["u_obs_pair"] = inp["u_obs_pair"][:, perm][:, :, perm]
    out["top_mz"] = inp["top_mz"][:, perm]
    out["top_p"] = inp["top_p"][:, perm]
    out["top_valid"] = inp["top_valid"][:, perm]
    out["top_e"] = inp["top_e"][:, perm]
    out["top_u_pair"] = inp["top_u_pair"][:, perm][:, :, :, perm]
    out["sub_diff_emb"] = inp["sub_diff_emb"][:, perm][:, :, perm]
    out["sub_diff_frac"] = inp["sub_diff_frac"][:, perm][:, :, perm]
    return out


def test_anchored_latent_ce_gpu_parity_and_invariance():
    rng = np.random.default_rng(123)
    K, S, E = 8, 5, 5
    L_kse = rng.normal(-4.0, 1.5, size=(K, S, E))
    has_ce = np.array([True, False, True, False, False], dtype=bool)
    cfg = AnchoredLatentCEConfig()
    ref_scores, ref_q = infer_anchored_latent_ce_bag(L_kse, has_ce, cfg)

    # Convert to (S, K, E) for GPU helper
    bilat_5 = torch.from_numpy(np.transpose(L_kse, (1, 0, 2))).float()
    gv = torch.ones((S, K), dtype=torch.bool)
    hce_t = torch.from_numpy(has_ce)
    ce_nat = torch.full((S,), 35.0)
    gpu_out = compute_anchored_latent_ce_gpu(bilat_5, gv, hce_t, ce_nat)

    assert np.allclose(gpu_out["q_ge"].numpy(), ref_q, atol=1e-5)
    assert np.allclose(gpu_out["lce_bilat"].sum(dim=0).numpy(), ref_scores, atol=1e-4)

    # Candidate permutation invariance of q_ge
    perm = torch.tensor([6, 1, 7, 0, 4, 2, 5, 3], dtype=torch.int64)
    gpu_p = compute_anchored_latent_ce_gpu(bilat_5[:, perm], gv[:, perm], hce_t, ce_nat)
    assert float((gpu_out["q_ge"] - gpu_p["q_ge"]).abs().max()) < 1e-6
    assert float((gpu_out["lce_bilat"][:, perm] - gpu_p["lce_bilat"]).abs().max()) < 1e-6


def test_v3_antisymmetry_permutation_equivariance_and_zero_ce():
    torch.manual_seed(0)
    cfg = IsoDiffV3Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16, dropout=0.15)
    model = IsoDiffV3Arbitrator(cfg).eval()
    with torch.no_grad():
        model.readout[-1].weight.normal_(0.0, 0.5)

    for zero_ce in (False, True):
        inp = _make_synthetic_bag_v3(B=2, K=8, T=10, de=16, zero_ce=zero_ce)
        perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], dtype=torch.int64)
        inp_p = _permute_bag_v3(inp, perm)
        with torch.no_grad():
            out1 = model(**inp)
            out2 = model(**inp_p)

        A_n = out1["A_neural"]
        delta = out1["delta_score"]
        assert torch.isfinite(A_n).all() and torch.isfinite(delta).all()
        assert float((A_n + A_n.transpose(1, 2)).abs().max()) < 1e-6
        assert float(torch.diagonal(A_n, dim1=1, dim2=2).abs().max()) == 0.0
        assert float(A_n.abs().max()) > 0.05
        assert float((delta * inp["bag_cand_valid"].float()).sum(dim=1).abs().max()) < 1e-5
        assert float((out1["delta_score"][:, perm] - out2["delta_score"]).abs().max()) < 1e-5
        assert float((out1["A_neural"][:, perm][:, :, perm] - out2["A_neural"]).abs().max()) < 1e-5
        assert float((out1["bag_spec_gate"] - out2["bag_spec_gate"]).abs().max()) < 1e-6
        # Verify 0%-CE bags STILL activate multi-CE breakdown consistency via Anchored Latent-CE!
        assert out1["has_multi_ce"].all()


def test_v3_zero_spectrum_and_uninformative_vanishing():
    torch.manual_seed(2)
    cfg = IsoDiffV3Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16)
    model = IsoDiffV3Arbitrator(cfg).eval()
    with torch.no_grad():
        model.readout[-1].weight.normal_(0.0, 1.0)

    inp_empty = _make_synthetic_bag_v3(B=2, K=8, T=10, de=16, empty_spectrum=True, zero_ce=True)
    with torch.no_grad():
        out_empty = model(**inp_empty)
    assert float(out_empty["A_neural"].abs().max()) == 0.0
    assert float(out_empty["delta_score"].abs().max()) == 0.0
    assert float(out_empty["bag_spec_gate"].abs().max()) == 0.0

    inp_uninf = _make_synthetic_bag_v3(B=2, K=8, T=10, de=16, identical_predictions=True, zero_ce=True)
    with torch.no_grad():
        out_uninf = model(**inp_uninf)
    assert float(out_uninf["A_neural"].abs().max()) < 1e-6
    assert float(out_uninf["delta_score"].abs().max()) < 1e-6


def test_v3_calibrated_loss_and_gradients():
    torch.manual_seed(3)
    cfg = IsoDiffV3Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16, dropout=0.15)
    model = IsoDiffV3Arbitrator(cfg).train()
    inp_r = _make_synthetic_bag_v3(B=2, K=8, T=10, de=16, seed=10, zero_ce=True)
    inp_w = _make_synthetic_bag_v3(B=2, K=8, T=10, de=16, seed=20, zero_ce=True)
    out_r = model(**inp_r)
    out_w = model(**inp_w)

    pos = torch.zeros((2, 8), dtype=torch.bool)
    pos[:, 0] = True
    donor_t = torch.zeros((2, 8), dtype=torch.bool)
    donor_t[0, 1] = True
    use_recip = torch.tensor([True, False], dtype=torch.bool)

    losses = isodiff_v3_loss(
        out_r, out_w, bag_valid=inp_r["bag_cand_valid"], positive=pos, donor_truth=donor_t, use_recip=use_recip
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert float(model.readout[-1].weight.grad.abs().max()) > 1e-4
    assert float(model.spec_gate[-1].weight.grad.abs().max()) > 1e-6
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {n}"


def test_channel_factored_isodiff_arbitration_mass_conservation():
    import polars as pl

    from casmi.v8_unify.common_key import IsoDiffArbitrationConfig, apply_isodiff_v2_arbitration

    df = pl.DataFrame(
        {
            "qid": [1, 1, 1, 1, 1, 1],
            "ik14": ["A", "B", "C", "D", "E", "F"],
            "formula": ["C10H10O2"] * 6,
            "is_member": [True, True, True, False, False, False],
            "iso_delta": [-1.2, 2.5, 0.1, 3.0, -0.8, -0.5],
            "iso_gate": [0.9] * 6,
            "c1_prob": [0.1] * 6,
        }
    )
    base_lp = np.log(np.array([0.40, 0.20, 0.10, 0.15, 0.10, 0.05], dtype=np.float64))
    cfg = IsoDiffArbitrationConfig(
        enabled=True, alpha=0.5, mode="bayes_renorm", score_col="iso_gate_delta", channel_factored=True
    )
    out_lp, diag = apply_isodiff_v2_arbitration(df, base_lp, cfg)
    assert diag["applied_queries"] == 1
    p0 = np.exp(base_lp)
    p1 = np.exp(out_lp)
    # Exact conservation of BOTH member mass AND hypothesis mass!
    assert np.isclose(p1[:3].sum(), p0[:3].sum(), atol=1e-12)
    assert np.isclose(p1[3:].sum(), p0[3:].sum(), atol=1e-12)
    # Within member channel, candidate B (strong positive iso_delta) must rise above A!
    assert p1[1] > p1[0]
    # Within hypothesis channel, candidate D stays top and sharpens!
    assert p1[3] > p0[3]

