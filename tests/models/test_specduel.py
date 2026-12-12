"""Unit tests for SpecDuel: antisymmetry, permutation equivariance, absent-peak contrast, WL uniqueness, and custody."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from casmi.forward.data import N_PEAK_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specduel.model import (
    ComparativeArbitrator,
    SpecDuelConfig,
    build_comparative_absent_tensor,
    specduel_loss,
)
from casmi.specduel.wl import (
    N_WL_FEATURES,
    WL_RADII,
    compute_wl_hashes,
    project_fragment_uniqueness,
    within_set_uniqueness,
)
from casmi.specworld.data import check_unsealed


def _synthetic_arbitrator_inputs(B: int = 2, K: int = 5, M_per_bag: int = 3, P_per_scan: int = 8, cfg: SpecDuelConfig | None = None, seed: int = 7):
    cfg = cfg or SpecDuelConfig()
    g = torch.Generator().manual_seed(seed)
    G = B * M_per_bag
    P_grp = G * P_per_scan
    T = cfg.top_ions
    de = cfg.d_frag_emb
    scan_dim = 2 * MAX_CE_VALUES + 8

    group_bag = torch.arange(B).repeat_interleave(M_per_bag)
    bag_cand_valid = torch.ones((B, K), dtype=torch.bool)
    bag_cand_valid[1, -1] = False  # test variable K across bags!
    group_valid = bag_cand_valid[group_bag]
    group_real = torch.ones(G, dtype=torch.bool)

    spec_ll = torch.randn((G, K), generator=g) * 5.0
    explained = torch.rand((G, K), generator=g)
    scan_feat = torch.randn((G, scan_dim), generator=g) * 0.2
    ce_vals = torch.tensor([10.0, 20.0, 40.0, 0.0, 0.0, 0.0]).repeat(G, 1)
    ce_known = torch.tensor([True, True, True, False, False, False]).repeat(G, 1)
    ce_known[-1] = False  # test unknown CE scan
    scan_min_w = torch.rand(G, generator=g) * 0.03
    prec_mz = 300.0 + torch.rand(G, generator=g) * 200.0

    gpeak_group = torch.arange(G).repeat_interleave(P_per_scan)
    gpeak_valid = torch.ones(P_grp, dtype=torch.bool)
    gain = torch.rand((P_grp, K), generator=g) * 4.0
    resp = torch.rand((P_grp, K), generator=g)
    supported = (torch.rand((P_grp, K), generator=g) > 0.3).float()
    dmz_ppm = torch.rand((P_grp, K), generator=g) * supported
    u_obs = torch.rand((P_grp, K, N_WL_FEATURES), generator=g) * supported[:, :, None]
    e_obs = torch.randn((P_grp, K, de), generator=g) * supported[:, :, None]
    peak_w = torch.rand(P_grp, generator=g) + 0.01
    peak_mz = 60.0 + torch.rand(P_grp, generator=g) * 220.0
    peak_noise = torch.randn(P_grp, generator=g)
    peak_feat = torch.randn((P_grp, N_PEAK_FEATURES), generator=g)

    top_mz = (80.0 + torch.rand((G, K, T), generator=g) * 200.0).double()
    top_p = torch.rand((G, K, T), generator=g) * 0.15
    top_p, order = torch.sort(top_p, dim=-1, descending=True)
    top_mz = torch.gather(top_mz, -1, order)
    top_valid = torch.ones((G, K, T), dtype=torch.bool)
    top_u = torch.rand((G, K, T, N_WL_FEATURES), generator=g)
    top_e = torch.randn((G, K, T, de), generator=g)

    return dict(
        group_bag=group_bag, group_valid=group_valid, group_real=group_real,
        n_bags=B, bag_cand_valid=bag_cand_valid,
        spec_ll=spec_ll, explained=explained, scan_feat=scan_feat,
        ce_vals=ce_vals, ce_known=ce_known, scan_min_w=scan_min_w, prec_mz=prec_mz,
        gpeak_group=gpeak_group, gpeak_valid=gpeak_valid,
        gain=gain, resp=resp, supported=supported, dmz_ppm=dmz_ppm,
        u_obs=u_obs, e_obs=e_obs, peak_w=peak_w, peak_mz=peak_mz,
        peak_noise=peak_noise, peak_feat=peak_feat,
        top_mz=top_mz, top_p=top_p, top_valid=top_valid, top_u=top_u, top_e=top_e,
    )


def _permute_inputs(inp: dict, perm: torch.Tensor) -> dict:
    out = dict(inp)
    for k in ("bag_cand_valid", "group_valid", "spec_ll", "explained", "gain", "resp", "supported", "dmz_ppm"):
        out[k] = inp[k][:, perm]
    for k in ("u_obs", "e_obs", "top_mz", "top_p", "top_valid", "top_u", "top_e"):
        out[k] = inp[k][:, perm, ...]
    return out


def test_antisymmetry_and_candidate_permutation_equivariance():
    torch.manual_seed(11)
    cfg = SpecDuelConfig(d_model=32, n_heads=4, n_axial_layers=2, top_ions=16, absent_per_cand=4)
    arb = ComparativeArbitrator(cfg)
    # Randomize zero-init final weights so the full nonlinear path is active!
    with torch.no_grad():
        for p in arb.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.2)
            elif p.ndim == 1:
                p.uniform_(-0.2, 0.2)

    inp = _synthetic_arbitrator_inputs(B=2, K=5, M_per_bag=3, P_per_scan=8, cfg=cfg)
    res = arb(**inp)
    A = res["A"]
    A_n = res["A_neural"]
    scores = res["scores"]

    # 1) Exact antisymmetry & zero diagonal & zero-sum scores.
    assert torch.allclose(A, -A.transpose(1, 2), atol=1e-6)
    assert torch.allclose(A_n, -A_n.transpose(1, 2), atol=1e-6)
    assert torch.allclose(torch.diagonal(A, dim1=1, dim2=2), torch.zeros(2, 5), atol=1e-7)
    for b in range(2):
        v = inp["bag_cand_valid"][b]
        assert abs(float(scores[b, v].sum())) < 1e-5
        assert float(scores[b, ~v].abs().sum()) == 0.0

    # 2) Exact candidate-permutation equivariance (scores, pairwise matrix A, and invariant bag_spec_gate).
    perm = torch.tensor([3, 0, 4, 1, 2])
    res_p = arb(**_permute_inputs(inp, perm))
    assert torch.allclose(res_p["scores"], scores[:, perm], atol=1e-5, rtol=1e-5)
    assert torch.allclose(res_p["A"], A[:, perm][:, :, perm], atol=1e-5, rtol=1e-5)
    assert torch.allclose(res_p["bag_spec_gate"], res["bag_spec_gate"], atol=1e-5, rtol=1e-5)
    assert ((res["bag_spec_gate"] > 0.0) & (res["bag_spec_gate"] < 1.0)).all()


def test_step_zero_exact_forward_v4_parity_and_gradients():
    torch.manual_seed(19)
    cfg = SpecDuelConfig(d_model=32, n_heads=4, n_axial_layers=2, top_ions=16, absent_per_cand=4)
    arb = ComparativeArbitrator(cfg)
    inp = _synthetic_arbitrator_inputs(B=2, K=5, M_per_bag=3, P_per_scan=6, cfg=cfg)
    # Make top_p and gain require grad to test end-to-end gradient flow into ChemAdapter inputs.
    inp["gain"] = inp["gain"].clone().requires_grad_(True)
    inp["top_p"] = inp["top_p"].clone().requires_grad_(True)
    res = arb(**inp)

    # At initialization: A_neural == 0 identically, alpha_g == 1/M_b, scores proportional to centered bag LL!
    assert float(res["A_neural"].abs().max()) == 0.0
    assert torch.allclose(res["alpha_g"], torch.full((6,), 1.0 / 3.0), atol=1e-6)
    ll_bag = inp["spec_ll"].view(2, 3, 5).sum(dim=1)
    for b in range(2):
        v = inp["bag_cand_valid"][b]
        k_val = int(v.sum())
        centered = ll_bag[b, v] - ll_bag[b, v].mean()
        expected = centered * (k_val / (k_val - 1))
        assert torch.allclose(res["scores"][b, v], expected, atol=1e-5)

    # Multi-task specduel_loss backward produces finite gradients without NaNs.
    positive = torch.zeros((2, 5), dtype=torch.bool)
    positive[:, 0] = True
    donor_truth = torch.zeros((2, 5), dtype=torch.bool)
    donor_truth[0, 1] = True  # bag 0: reciprocal pair; bag 1: foreign spectrum null!
    loss, parts = specduel_loss(
        res["scores"], res["A"], res["scores"], res["A"], res["A_neural"],
        incumbent=torch.zeros((2, 5)),
        positive=positive,
        valid=inp["bag_cand_valid"],
        mined_valid=inp["bag_cand_valid"],
        wrong_valid=inp["bag_cand_valid"],
        donor_truth=donor_truth,
        anchor_scale=arb.anchor_scale,
        s_neural_wrong=res["scores_neural"],
        rel_logit=res["rel_logit"],
        group_real=inp["group_real"],
        bag_spec_gate_right=res["bag_spec_gate"],
        bag_spec_gate_wrong=res["bag_spec_gate"],
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())
    loss.backward()
    assert inp["gain"].grad is not None and torch.isfinite(inp["gain"].grad).all()
    assert inp["top_p"].grad is not None and torch.isfinite(inp["top_p"].grad).all()
    assert arb.duel_mlp[-1].weight.grad is not None and arb.duel_mlp[-1].weight.grad.abs().sum() > 0
    assert arb.spec_gate[-1].weight.grad is not None and arb.spec_gate[-1].weight.grad.abs().sum() > 0


def test_comparative_absent_peak_falsification_and_shared_cancellation():
    """Verify candidate-specific absent ion is flagged while shared absent ion cancels cleanly."""
    G, K, T, de = 1, 4, 8, 8
    top_mz = torch.zeros((G, K, T), dtype=torch.float64)
    top_p = torch.zeros((G, K, T), dtype=torch.float32)
    top_valid = torch.zeros((G, K, T), dtype=torch.bool)
    top_u = torch.zeros((G, K, T, N_WL_FEATURES), dtype=torch.float32)
    top_e = torch.zeros((G, K, T, de), dtype=torch.float32)
    cand_valid = torch.ones((G, K), dtype=torch.bool)
    prec_mz = torch.tensor([350.0])

    # Shared absent ion at m/z 215.1000 predicted identically (P = 0.20) by ALL 4 candidates!
    top_mz[0, :, 0] = 215.1000
    top_p[0, :, 0] = 0.20
    top_valid[0, :, 0] = True

    # Candidate-specific absent ion at m/z 181.0500 predicted ONLY by candidate 0 (P = 0.25, unique atoms u = 1)!
    top_mz[0, 0, 1] = 181.0500
    top_p[0, 0, 1] = 0.25
    top_valid[0, 0, 1] = True
    top_u[0, 0, 1, :] = 1.0

    out = build_comparative_absent_tensor(
        top_mz, top_p, top_valid, top_u, top_e, cand_valid, prec_mz,
        absent_per_cand=3, prob_floor=0.01, tol_ppm=15.0, tol_abs=0.003, max_channels=32,
    )
    chan_mz = out["chan_mz"][0]
    chan_w = out["chan_w"][0]
    chan_valid = out["chan_valid"][0]
    P_dm = out["P_diff_mean"][0]
    P_dmin = out["P_diff_min"][0]

    shared_idx = (chan_valid & ((chan_mz - 215.10).abs() < 0.01)).nonzero(as_tuple=True)[0]
    unique_idx = (chan_valid & ((chan_mz - 181.05).abs() < 0.01)).nonzero(as_tuple=True)[0]

    # 1) Shared absent ion appears 4 times -> exact 1/mult weighting sums to 1.0 (not 4.0) AND contrasts are EXACT ZERO!
    assert len(shared_idx) == 4
    assert torch.allclose(chan_w[shared_idx].sum(), torch.tensor(1.0), atol=1e-6)
    assert float(P_dm[shared_idx].abs().max()) < 1e-6
    assert float(P_dmin[shared_idx].abs().max()) < 1e-6

    # 2) Candidate-0-specific absent ion appears once -> full weight 1.0, strong positive contrast on cand 0 only!
    assert len(unique_idx) == 1
    u_j = int(unique_idx[0])
    assert float(chan_w[u_j]) == pytest.approx(1.0)
    assert float(P_dm[u_j, 0]) == pytest.approx(0.25 * 0.75, abs=1e-6)
    assert float(P_dmin[u_j, 0]) == pytest.approx(0.25, abs=1e-6)
    assert torch.allclose(P_dmin[u_j, 1:], torch.zeros(3), atol=1e-6)

    # 3) Wide-K (K=32 > max_channels=16) permutation equivariance check!
    K_wide = 32
    g = torch.Generator().manual_seed(42)
    wmz = (100.0 + torch.rand((1, K_wide, 8), generator=g) * 150.0).double()
    wp = torch.rand((1, K_wide, 8), generator=g) * 0.2
    wp, ord_ = torch.sort(wp, dim=-1, descending=True)
    wmz = torch.gather(wmz, -1, ord_)
    wv = torch.ones((1, K_wide, 8), dtype=torch.bool)
    wu = torch.rand((1, K_wide, 8, N_WL_FEATURES), generator=g)
    we = torch.randn((1, K_wide, 8, de), generator=g)
    cv = torch.ones((1, K_wide), dtype=torch.bool)
    out_a = build_comparative_absent_tensor(wmz, wp, wv, wu, we, cv, prec_mz, max_channels=16)
    perm_w = torch.randperm(K_wide, generator=g)
    out_b = build_comparative_absent_tensor(
        wmz[:, perm_w], wp[:, perm_w], wv[:, perm_w], wu[:, perm_w], we[:, perm_w], cv[:, perm_w], prec_mz, max_channels=16
    )
    # Multiplicity-weighted total absent mass per candidate must be strictly permutation-equivariant!
    mass_a = (out_a["chan_w"][:, :, None] * out_a["P_k"]).sum(dim=1)
    mass_b = (out_b["chan_w"][:, :, None] * out_b["P_k"]).sum(dim=1)
    assert torch.allclose(mass_b, mass_a[:, perm_w], atol=1e-5)


def test_wl_uniqueness_shared_vs_unique_atoms_and_fragment_projection():
    """Two 4-atom isomers sharing a C-C-C chain, differing at atom 3 (O vs N)."""
    # Molecule 0: C(0)-C(1)-C(2)-O(3); Molecule 1: C(0)-C(1)-C(2)-N(3)
    af = torch.zeros((8, 9), dtype=torch.uint8)
    af[[0, 1, 2, 4, 5, 6], 0] = 6  # Carbon
    af[3, 0] = 8  # Oxygen (unique to mol 0)
    af[7, 0] = 7  # Nitrogen (unique to mol 1)
    af[[0, 3, 4, 7], 1] = 1  # degree 1
    af[[1, 2, 5, 6], 1] = 2  # degree 2

    bonds = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 1], [1, 2], [2, 3]], dtype=torch.int64)
    bf = torch.ones((6, 3), dtype=torch.uint8)
    atom_valid = torch.ones(8, dtype=torch.bool)
    bond_valid = torch.ones(6, dtype=torch.bool)
    atom_mol_start = torch.tensor([0, 4], dtype=torch.int64)
    bond_mol = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)

    h = compute_wl_hashes(af, atom_valid, bonds, bf, bond_valid, atom_mol_start, bond_mol)
    assert h.shape == (8, WL_RADII)
    # At r=0: C(0) matches C(4), C(1) matches C(5), C(2) matches C(6); O(3) != N(7).
    assert h[0, 0] == h[4, 0] and h[1, 0] == h[5, 0] and h[2, 0] == h[6, 0]
    assert h[3, 0] != h[7, 0]
    # At r=1: atom 2 is bonded to O vs N -> h[2, 1] != h[6, 1], while atom 0 is still C-C -> h[0, 1] == h[4, 1]!
    assert h[2, 1] != h[6, 1]
    assert h[0, 1] == h[4, 1]

    hashes_bag = h.view(1, 2, 4, WL_RADII)
    av_bag = torch.ones((1, 2, 4), dtype=torch.bool)
    cv_bag = torch.ones((1, 2), dtype=torch.bool)
    u = within_set_uniqueness(hashes_bag, av_bag, cv_bag)  # (1, 2, 4, 4)
    # r=0: atoms 0,1,2 shared (u=0), atom 3 unique (u=1)
    assert torch.allclose(u[0, 0, :3, 0], torch.zeros(3))
    assert float(u[0, 0, 3, 0]) == pytest.approx(1.0)
    # r=1: atom 0 still shared (u=0), atoms 2 & 3 unique (u=1)
    assert float(u[0, 0, 0, 1]) == pytest.approx(0.0)
    assert float(u[0, 0, 2, 1]) == pytest.approx(1.0)

    # Project onto 2 fragments of mol 0:
    # frag 0 = {atom 0, atom 1} (shared core, cut bond (1, 2))
    # frag 1 = {atom 2, atom 3} (unique tail, cut bond (1, 2))
    frag_u = project_fragment_uniqueness(
        u.view(2, 4, WL_RADII),
        torch.tensor([4, 4], dtype=torch.int64),
        torch.tensor([0b0011, 0b1100], dtype=torch.int64),
        torch.zeros(2, dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int64),
        torch.tensor([[1], [1]], dtype=torch.int64),
        torch.tensor([[2], [2]], dtype=torch.int64),
        torch.tensor([[True], [True]], dtype=torch.bool),
    )
    # frag 0 interior at r=0 is 0.0, exterior (neutral loss {2, 3}) has mean 0.5!
    assert float(frag_u[0, 0]) == pytest.approx(0.0)   # u_in r=0
    assert float(frag_u[0, 8]) == pytest.approx(0.5)   # u_out r=0
    # frag 1 interior at r=0 has mean 0.5 and max 1.0!
    assert float(frag_u[1, 0]) == pytest.approx(0.5)   # u_in r=0
    assert float(frag_u[1, 4]) == pytest.approx(1.0)   # u_max r=0
    assert float(frag_u[1, 8]) == pytest.approx(0.0)   # u_out r=0


def test_zero_exposure_h2_custody_guard():
    with pytest.raises(ValueError):
        check_unsealed(Path("data/splits/h2_frozen_20261127/queries.parquet"))
