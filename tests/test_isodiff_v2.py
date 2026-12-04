"""Unit tests for IsoDiff-v2: exact antisymmetry, permutation equivariance, zero/uninformative-spectrum vanishing,
pairwise WL multiset difference, dual-polarity/multi-CE cross-view activation, and non-dormant gradient flow.
"""

from __future__ import annotations

import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.isodiff_v2.graph_diff import (
    N_PAIR_WL_FEATURES,
    WL_RADII,
    build_fragment_atom_masks,
    compute_pairwise_wl_diff,
    project_pair_diff_from_masks,
)
from casmi.isodiff_v2.model import IsoDiffV2Arbitrator, IsoDiffV2Config, isodiff_v2_loss
from casmi.spectra import MAX_CE_VALUES


def _make_synthetic_bag(
    *,
    B: int = 2,
    K: int = 8,
    M_per_bag: int = 4,
    P_per_scan: int = 12,
    T: int = 10,
    de: int = 48,
    seed: int = 42,
    dual_pol: bool = True,
    multi_ce: bool = True,
    empty_spectrum: bool = False,
    identical_predictions: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    G = B * M_per_bag
    P_grp = G * P_per_scan
    scan_dim = 2 * MAX_CE_VALUES + 8

    group_bag = torch.arange(B, dtype=torch.int64).repeat_interleave(M_per_bag)
    bag_cand_valid = torch.ones((B, K), dtype=torch.bool)
    bag_cand_valid[1, -2:] = False  # test variable K <= 8 masking!
    group_valid = bag_cand_valid[group_bag]
    group_real = torch.ones(G, dtype=torch.bool)
    gpeak_group = torch.arange(G, dtype=torch.int64).repeat_interleave(P_per_scan)
    gpeak_valid = torch.ones(P_grp, dtype=torch.bool)

    spec_ll = torch.randn((G, K), generator=g) * 2.0 - 5.0
    bilateral_ll = spec_ll - 0.3 * torch.rand((G, K), generator=g)
    explained = torch.rand((G, K), generator=g) * 0.6 + 0.2
    spec_charge = torch.ones(G, dtype=torch.float32)
    if dual_pol:
        spec_charge[1::2] = -1.0

    ce_vals = torch.zeros((G, MAX_CE_VALUES), dtype=torch.float32)
    ce_known = torch.zeros((G, MAX_CE_VALUES), dtype=torch.bool)
    if multi_ce:
        ces = [15.0, 35.0, 60.0, 20.0]
        for i in range(G):
            ce_vals[i, 0] = ces[i % len(ces)]
            ce_known[i, 0] = True
            if i % 4 == 3:
                ce_vals[i, 1] = 40.0
                ce_vals[i, 2] = 60.0
                ce_known[i, 1:3] = True

    scan_feat = torch.randn((G, scan_dim), generator=g) * 0.2
    scan_min_w = torch.full((G,), 0.01, dtype=torch.float32)
    prec_mz = torch.full((G,), 350.2, dtype=torch.float32)

    gain = F_relu(torch.randn((P_grp, K), generator=g) * 1.5 + 0.5)
    resp = torch.sigmoid(torch.randn((P_grp, K), generator=g))
    supported = (gain > 0.1).float()
    dmz_ppm = torch.rand((P_grp, K), generator=g) * 0.5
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

    if identical_predictions:
        # Completely DIFFERENT graphs (u_obs_pair, top_u_pair, sub_diff_emb, e_obs, top_e all distinct!)
        # yet IDENTICAL Forward-v5 predictions across all candidates!
        spec_ll = spec_ll[:, :1].expand(G, K).clone()
        bilateral_ll = bilateral_ll[:, :1].expand(G, K).clone()
        explained = explained[:, :1].expand(G, K).clone()
        gain = gain[:, :1].expand(P_grp, K).clone()
        resp = resp[:, :1].expand(P_grp, K).clone()
        supported = supported[:, :1].expand(P_grp, K).clone()
        dmz_ppm = dmz_ppm[:, :1].expand(P_grp, K).clone()
        top_mz = top_mz[:, :1, :].expand(G, K, T).clone()
        top_p = top_p[:, :1, :].expand(G, K, T).clone()
        top_valid = top_valid[:, :1, :].expand(G, K, T).clone()

    return {
        "group_bag": group_bag,
        "group_valid": group_valid,
        "group_real": group_real,
        "n_bags": B,
        "bag_cand_valid": bag_cand_valid,
        "spec_ll": spec_ll,
        "bilateral_ll": bilateral_ll,
        "explained": explained,
        "spec_charge": spec_charge,
        "scan_feat": scan_feat,
        "ce_vals": ce_vals,
        "ce_known": ce_known,
        "scan_min_w": scan_min_w,
        "prec_mz": prec_mz,
        "gpeak_group": gpeak_group,
        "gpeak_valid": gpeak_valid,
        "gain": gain,
        "resp": resp,
        "supported": supported,
        "dmz_ppm": dmz_ppm,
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


def F_relu(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x)


def _permute_bag_inputs(inp: dict[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    """Apply candidate permutation `perm` along candidate axes of synthetic bag inputs."""
    out = dict(inp)
    for k in ("group_valid", "bag_cand_valid", "spec_ll", "bilateral_ll", "explained", "gain", "resp", "supported", "dmz_ppm"):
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


def test_exact_antisymmetry_and_zero_sum():
    torch.manual_seed(0)
    cfg = IsoDiffV2Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16)
    model = IsoDiffV2Arbitrator(cfg).eval()
    # Amplify readout weights to stress non-trivial logits (not near-zero init!)
    with torch.no_grad():
        model.readout[-1].weight.normal_(0.0, 0.5)

    inp = _make_synthetic_bag(B=2, K=8, T=10, de=16)
    with torch.no_grad():
        out = model(**inp)
    A_n = out["A_neural"]
    A_t = out["A_total"]
    delta = out["delta_score"]

    assert torch.isfinite(A_n).all()
    assert torch.isfinite(A_t).all()
    assert torch.isfinite(delta).all()
    # Exact antisymmetry A == -A^T
    assert float((A_n + A_n.transpose(1, 2)).abs().max()) < 1e-6
    assert float((A_t + A_t.transpose(1, 2)).abs().max()) < 1e-5
    # Exact zero diagonal
    diag = torch.diagonal(A_n, dim1=1, dim2=2)
    assert float(diag.abs().max()) == 0.0
    # Strictly non-dormant logits!
    assert float(A_n.abs().max()) > 0.05
    # Exact zero-sum Copeland projection over valid candidates
    valid_sum = (delta * inp["bag_cand_valid"].float()).sum(dim=1)
    assert float(valid_sum.abs().max()) < 1e-5
    # Invalid slots strictly 0.0
    assert float(delta[~inp["bag_cand_valid"]].abs().max()) == 0.0


def test_exact_candidate_permutation_equivariance():
    torch.manual_seed(1)
    cfg = IsoDiffV2Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16)
    model = IsoDiffV2Arbitrator(cfg).eval()
    with torch.no_grad():
        model.readout[-1].weight.normal_(0.0, 0.5)

    inp = _make_synthetic_bag(B=2, K=8, T=10, de=16)
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], dtype=torch.int64)
    inp_p = _permute_bag_inputs(inp, perm)

    with torch.no_grad():
        out1 = model(**inp)
        out2 = model(**inp_p)

    # delta_score(pi(C)) == pi(delta_score(C))
    d1_p = out1["delta_score"][:, perm]
    assert float((d1_p - out2["delta_score"]).abs().max()) < 1e-5
    # A_neural(pi(i), pi(j)) == A_neural(i, j)
    A1_p = out1["A_neural"][:, perm][:, :, perm]
    assert float((A1_p - out2["A_neural"]).abs().max()) < 1e-5
    # Candidate-symmetric spectrum gate must be strictly invariant!
    assert float((out1["bag_spec_gate"] - out2["bag_spec_gate"]).abs().max()) < 1e-6


def test_exact_zero_spectrum_and_uninformative_vanishing():
    torch.manual_seed(2)
    cfg = IsoDiffV2Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16)
    model = IsoDiffV2Arbitrator(cfg).eval()
    with torch.no_grad():
        model.readout[-1].weight.normal_(0.0, 1.0)

    # 1) Empty spectrum (peak_w == 0, explained == 0): bit-exact 0.0!
    inp_empty = _make_synthetic_bag(B=2, K=8, T=10, de=16, empty_spectrum=True)
    with torch.no_grad():
        out_empty = model(**inp_empty)
    assert float(out_empty["A_neural"].abs().max()) == 0.0
    assert float(out_empty["delta_score"].abs().max()) == 0.0
    assert float(out_empty["bag_spec_gate"].abs().max()) == 0.0

    # 2) Uninformative spectrum (different molecular graphs, identical Forward-v5 predictions): exact 0.0!
    inp_uninf = _make_synthetic_bag(B=2, K=8, T=10, de=16, identical_predictions=True)
    with torch.no_grad():
        out_uninf = model(**inp_uninf)
    assert float(out_uninf["A_neural"].abs().max()) < 1e-6
    assert float(out_uninf["delta_score"].abs().max()) < 1e-6


def test_pairwise_wl_multiset_diff_and_projection():
    # Molecule 0 has hashes [10, 10, 20]; Molecule 1 has hashes [10, 30, 40]
    hashes = torch.tensor(
        [[[[10], [10], [20]], [[10], [30], [40]]]],
        dtype=torch.int64,
    ).expand(1, 2, 3, WL_RADII)
    avalid = torch.ones((1, 2, 3), dtype=torch.bool)
    cvalid = torch.ones((1, 2), dtype=torch.bool)

    diff = compute_pairwise_wl_diff(hashes, avalid, cvalid)  # (1, 2, 2, 3, 4)
    # Diagonal strictly 0
    assert float(diff[0, 0, 0].abs().max()) == 0.0
    assert float(diff[0, 1, 1].abs().max()) == 0.0
    # Mol 0 vs Mol 1: hash 10 appears 2x in mol 0 and 1x in mol 1 -> excess (2-1)/2 = 0.5; hash 20 -> 1.0!
    assert torch.allclose(diff[0, 0, 1, 0], torch.full((WL_RADII,), 0.5))
    assert torch.allclose(diff[0, 0, 1, 1], torch.full((WL_RADII,), 0.5))
    assert torch.allclose(diff[0, 0, 1, 2], torch.full((WL_RADII,), 1.0))
    # Mol 1 vs Mol 0: hash 10 appears 1x in mol 1 and 2x in mol 0 -> excess 0.0; hashes 30, 40 -> 1.0!
    assert torch.allclose(diff[0, 1, 0, 0], torch.zeros(WL_RADII))
    assert torch.allclose(diff[0, 1, 0, 1], torch.ones(WL_RADII))
    assert torch.allclose(diff[0, 1, 0, 2], torch.ones(WL_RADII))

    # Fragment mask projection test
    m_in, n_in, m_cut = build_fragment_atom_masks(
        torch.tensor([0b101, 0b010], dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        torch.tensor([[0], [1]], dtype=torch.int64),
        torch.tensor([[2], [2]], dtype=torch.int64),
        torch.tensor([[True], [True]]),
        atom_cap=3,
    )
    proj = project_pair_diff_from_masks(
        m_in[None], n_in[None], m_cut[None], torch.tensor([[3.0, 3.0]]), diff
    )
    assert proj.shape == (1, 2, 2, N_PAIR_WL_FEATURES)
    # Candidate 0 fragment 0b101 (atoms 0, 2) vs candidate 1: u_in = (0.5 + 1.0)/2 = 0.75, u_out (atom 1) = 0.5, u_cut = 0.75
    assert torch.allclose(proj[0, 0, 1, :WL_RADII], torch.full((WL_RADII,), 0.75))
    assert torch.allclose(proj[0, 0, 1, WL_RADII : 2 * WL_RADII], torch.full((WL_RADII,), 0.5))
    assert torch.allclose(proj[0, 0, 1, 2 * WL_RADII :], torch.full((WL_RADII,), 0.75))


def test_direct_loss_and_non_dormant_gradients():
    torch.manual_seed(3)
    cfg = IsoDiffV2Config(d_model=32, d_frag_emb=16, top_ions=10, max_absent_channels=16)
    model = IsoDiffV2Arbitrator(cfg).train()
    inp_r = _make_synthetic_bag(B=2, K=8, T=10, de=16, seed=10, dual_pol=True, multi_ce=True)
    inp_w = _make_synthetic_bag(B=2, K=8, T=10, de=16, seed=20, dual_pol=True, multi_ce=True)

    out_r = model(**inp_r)
    out_w = model(**inp_w)
    assert out_r["has_both_pol"].all()
    assert out_r["has_multi_ce"].all()

    pos = torch.zeros((2, 8), dtype=torch.bool)
    pos[:, 0] = True
    donor_t = torch.zeros((2, 8), dtype=torch.bool)
    donor_t[0, 1] = True
    use_recip = torch.tensor([True, False], dtype=torch.bool)

    losses = isodiff_v2_loss(
        out_r, out_w, bag_valid=inp_r["bag_cand_valid"], positive=pos, donor_truth=donor_t, use_recip=use_recip
    )
    losses["loss"].backward()

    # Verify non-zero finite gradients reach readout, cross-attn queries, and spectrum gate!
    assert torch.isfinite(losses["loss"])
    assert float(model.readout[-1].weight.grad.abs().max()) > 1e-4
    assert float(model.sub_obs_q[-1].weight.grad.abs().max()) > 1e-6
    assert float(model.spec_gate[-1].weight.grad.abs().max()) > 1e-6
    # Verify ALL trainable parameter grads are strictly finite with padding bags AND single-polarity bags!
    model.zero_grad(set_to_none=True)
    inp_pad = _make_synthetic_bag(B=2, K=8, T=10, de=16, seed=30, dual_pol=False, multi_ce=False)
    inp_pad["bag_cand_valid"][1, :] = False
    inp_pad["group_valid"][4:, :] = False
    inp_pad["group_real"][4:] = False
    out_p = model(**inp_pad)
    pos_p = torch.zeros((2, 8), dtype=torch.bool)
    pos_p[0, 0] = True
    lp = isodiff_v2_loss(out_p, None, bag_valid=inp_pad["bag_cand_valid"], positive=pos_p, donor_truth=None, use_recip=None)
    lp["loss"].backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {n} with padding/single-pol bag!"
