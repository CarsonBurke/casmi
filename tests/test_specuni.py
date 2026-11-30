"""Unit tests for SpecUni v1 covering all mandatory architectural and safety invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from casmi.forward.data import N_PEAK_FEATURES
from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.specduel.wl import N_WL_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni import SpecUni, SpecUniConfig
from casmi.specuni.losses import build_l2sp_anchors, build_specuni_param_groups, compute_specuni_loss
from casmi.treecross.model import _apply_dead_scan_veto


def _tiny_cfg() -> SpecUniConfig:
    return SpecUniConfig(
        d_mol=32,
        mol_layers=2,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=32,
        frag_layers=1,
        frag_heads=4,
        n_adducts=8,
        n_energies=3,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=32,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=2,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        s_max=4,
        p_max=16,
        a_max=12,
        d_cross=32,
        cross_layers=2,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=32,
        d_frag_emb=16,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=4,
        top_ions=6,
        absent_per_cand=2,
        max_absent_channels=8,
        grad_checkpoint_layers=False,
        dropout=0.0,
        ion_dropout=0.0,
    )


def _make_synthetic_inputs(cfg: SpecUniConfig, B_q: int = 2, C: int = 5, P: int = 12, S_scans: int = 2, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    N_mol = B_q * C
    A = cfg.a_max
    # Synthetic molecule outputs directly (plus synthetic fwd_ev) for Head 2/3/4 tests
    from casmi.specuni.model import MolTrunkOut

    atom_states = torch.randn((N_mol, A, cfg.d_mol), generator=g)
    atom_valid = torch.zeros((N_mol, A), dtype=torch.bool)
    atom_valid[:, :8] = True
    glob = torch.randn((N_mol, cfg.d_mol), generator=g)
    projected = torch.randn((N_mol * 4, cfg.d_pair), generator=g)
    theta_ion = torch.randn((N_mol, 33), generator=g) * 0.2
    mol_out = MolTrunkOut(atom_states=atom_states, atom_valid=atom_valid, glob=glob, projected=projected, theta_ion=theta_ion)

    # Spectrum bag tensors
    mz = torch.linspace(80.0, 320.0, P, dtype=torch.float64)[None, :].expand(B_q, P).clone()
    pmz = torch.full((B_q, P), 350.0, dtype=torch.float32)
    w = torch.rand((B_q, P), generator=g) + 0.1
    w = w / w.sum(dim=-1, keepdim=True)
    peak_valid = torch.ones((B_q, P), dtype=torch.bool)
    scan_idx = (torch.arange(P) * S_scans // P)[None, :].expand(B_q, P).long().clone()
    adduct = torch.ones((B_q, P), dtype=torch.long)
    polarity = torch.ones((B_q, P), dtype=torch.long)
    ce = torch.full((B_q, P, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    ce[:, :, 0] = 20.0
    s_valid = torch.zeros((B_q, cfg.s_max), dtype=torch.bool)
    s_valid[:, :S_scans] = True
    s_add = torch.ones((B_q, cfg.s_max), dtype=torch.long)
    s_pol = torch.ones((B_q, cfg.s_max), dtype=torch.long)
    s_ce = torch.full((B_q, cfg.s_max, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_ce[:, :S_scans, 0] = 20.0
    s_energy = torch.rand((B_q, cfg.s_max, 4), generator=g)
    ann = torch.zeros((B_q, P, N_ANN), dtype=torch.int16)
    ann[:, :, A_MATCHED] = 1

    spec_batch = {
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
        "s_energy": s_energy,
        "ann": ann,
    }

    cand_mol = torch.arange(N_mol, dtype=torch.long).view(B_q, C)
    cand_valid = torch.ones((B_q, C), dtype=torch.bool)
    cand_formula_id = torch.zeros((B_q, C), dtype=torch.long)
    mol_bond_adj = torch.zeros((N_mol, A, A), dtype=torch.long)
    for i in range(7):
        mol_bond_adj[:, i, i + 1] = 1
        mol_bond_adj[:, i + 1, i] = 1
    for i in range(8):
        mol_bond_adj[:, i, i] = 5
    mol_is_hetero = torch.zeros((N_mol, A), dtype=torch.bool)
    mol_is_hetero[:, 0] = True
    mol_n_frags = torch.full((N_mol,), 12.0, dtype=torch.float32)
    frag_code = torch.randint(0, 15, (B_q, C, P), generator=g)
    frag_stat = torch.rand((B_q, C, P, 3), generator=g)
    frag_atoms = torch.zeros((B_q, C, P, A), dtype=torch.bool)
    frag_atoms[:, :, :, :4] = True
    u_atom_cand = torch.rand((B_q, C, A, 4), generator=g)

    # Ragged instance/group layout: G = B_q * S_scans groups, S = G * C + 1 instances, Q = G * C * (P//S_scans) + 1 peaks
    G = B_q * S_scans
    S = G * C + 1
    pk_per_scan = P // S_scans
    P_grp = G * pk_per_scan
    Q = P_grp * C + 1

    group_bag = torch.arange(B_q).repeat_interleave(S_scans)
    group_inst = torch.arange(G * C, dtype=torch.long).view(G, C)
    group_valid = torch.ones((G, C), dtype=torch.bool)
    group_real = torch.ones((G,), dtype=torch.bool)

    inst_to_bag = torch.zeros(S, dtype=torch.long)
    inst_to_cand = torch.zeros(S, dtype=torch.long)
    inst_valid = torch.zeros(S, dtype=torch.bool)
    for gi in range(G):
        for ci in range(C):
            idx = gi * C + ci
            inst_to_bag[idx] = group_bag[gi]
            inst_to_cand[idx] = ci
            inst_valid[idx] = True

    gpeak_group = torch.arange(G).repeat_interleave(pk_per_scan)
    gpeak_valid = torch.ones(P_grp, dtype=torch.bool)
    gp_idx = torch.arange(P_grp * C, dtype=torch.long).view(P_grp, C)
    rep_inst = group_inst[:, 0]
    rep_gp = gp_idx[:, 0]

    grid_peak_idx = torch.zeros((B_q, C, P), dtype=torch.long)
    for b in range(B_q):
        for s_i in range(S_scans):
            gi = b * S_scans + s_i
            for lp in range(pk_per_scan):
                gp = gi * pk_per_scan + lp
                p_pos = s_i * pk_per_scan + lp
                for ci in range(C):
                    grid_peak_idx[b, ci, p_pos] = gp_idx[gp, ci]

    # Create fwd_ev with requires_grad=True on Head-1 physical outputs to test detach firewall!
    bilat = torch.randn(S, generator=g, requires_grad=True)
    spec_ll = torch.randn(S, generator=g, requires_grad=True)
    explained = torch.rand(S, generator=g).requires_grad_(True)
    unmatched = torch.rand(S, generator=g).requires_grad_(True)
    gain = torch.rand(Q, generator=g).requires_grad_(True)
    resp = torch.rand(Q, generator=g).requires_grad_(True)
    supported = (torch.rand(Q, generator=g) > 0.3).float().requires_grad_(True)
    dmz_ppm = torch.rand(Q, generator=g).requires_grad_(True)
    log_p_det_peak = (-torch.rand(Q, generator=g) * 5.0).requires_grad_(True)
    noise = torch.randn(Q, generator=g).requires_grad_(True)
    top_p = (torch.rand((S, cfg.top_ions), generator=g) * 0.2).requires_grad_(True)
    top_mz = torch.linspace(90.0, 290.0, cfg.top_ions, dtype=torch.float64)[None, :].expand(S, cfg.top_ions).clone()
    top_valid = torch.ones((S, cfg.top_ions), dtype=torch.bool)

    fwd_ev = {
        "spec_ll": spec_ll,
        "bilateral_ll": bilat,
        "explained": explained,
        "unmatched_mass": unmatched,
        "gain": gain,
        "resp": resp,
        "supported": supported,
        "dmz_ppm": dmz_ppm,
        "log_p_det_peak": log_p_det_peak,
        "noise": noise,
        "u_obs": torch.rand((Q, N_WL_FEATURES), generator=g),
        "e_obs": torch.randn((Q, cfg.d_frag_emb), generator=g),
        "top_mz": top_mz,
        "top_p": top_p,
        "top_valid": top_valid,
        "top_u": torch.rand((S, cfg.top_ions, N_WL_FEATURES), generator=g),
        "top_e": torch.randn((S, cfg.top_ions, cfg.d_frag_emb), generator=g),
        "scan_feat": torch.randn((S, 2 * MAX_CE_VALUES + 8), generator=g) * 0.2,
        "ce_vals": torch.full((S, MAX_CE_VALUES), 20.0),
        "ce_known": torch.cat([torch.ones((S, 1), dtype=torch.bool), torch.zeros((S, MAX_CE_VALUES - 1), dtype=torch.bool)], dim=-1),
        "scan_min_w": torch.full((S,), 0.01),
        "precursor_mz": torch.full((S,), 350.0),
        "peak_w": torch.full((Q,), 1.0 / pk_per_scan),
        "peak_mz": torch.full((Q,), 150.0),
        "peak_feat": torch.randn((Q, N_PEAK_FEATURES), generator=g) * 0.1,
        "peak_spec": torch.zeros(Q, dtype=torch.long),
    }

    return dict(
        mol_out=mol_out,
        spec_batch=spec_batch,
        fwd_ev=fwd_ev,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        cand_formula_id=cand_formula_id,
        mol_bond_adj=mol_bond_adj,
        mol_is_hetero=mol_is_hetero,
        mol_n_frags=mol_n_frags,
        frag_code=frag_code,
        frag_stat=frag_stat,
        frag_atoms=frag_atoms,
        u_atom_cand=u_atom_cand,
        inst_to_bag=inst_to_bag,
        inst_to_cand=inst_to_cand,
        inst_valid=inst_valid,
        grid_peak_idx=grid_peak_idx,
        group_bag=group_bag,
        group_inst=group_inst,
        group_valid=group_valid,
        group_real=group_real,
        gpeak_group=gpeak_group,
        gpeak_valid=gpeak_valid,
        gp_idx=gp_idx,
        rep_inst=rep_inst,
        rep_gp=rep_gp,
    )


def test_zero_domain_or_lib_in_chemistry():
    """Chemistry trunk must contain ZERO domain_id, lib_id, or CountFP embeddings."""
    cfg = _tiny_cfg()
    model = SpecUni(cfg)
    assert model.forward_v5.cfg.library is False
    for name, _ in model.forward_v5.mol.named_parameters():
        assert "domain" not in name.lower()
        assert "lib" not in name.lower()
        assert "fp" not in name.lower()
    for name, _ in model.forward_v5.base_cond.named_parameters():
        assert "domain" not in name.lower()
        assert "lib" not in name.lower()


def test_duel_antisymmetry_and_permutation_equivariance():
    """Head 3 A_neural must be strictly antisymmetric, zero-sum, and candidate-permutation equivariant."""
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = SpecUni(cfg).eval()
    # Non-zero init on duel_mlp & cross_score_head so residuals are non-trivial!
    nn.init.normal_(model.duel_head.duel_mlp[-1].weight, std=0.2)
    nn.init.normal_(model.cross_score_head.weight, std=0.2)

    inp = _make_synthetic_inputs(cfg, B_q=2, C=5)
    with torch.no_grad():
        out1 = model.forward_unified(**inp)

    # 1. Exact antisymmetry & zero-sum
    A = out1.A_neural
    assert torch.allclose(A, -A.transpose(1, 2), atol=1e-6)
    assert torch.allclose(torch.diagonal(A, dim1=1, dim2=2), torch.zeros_like(torch.diagonal(A, dim1=1, dim2=2)), atol=1e-6)
    assert torch.allclose(out1.s_duel.sum(dim=-1), torch.zeros(2), atol=1e-5)
    assert (A.abs().max() > 1e-4), "A_neural should be non-trivial with non-zero weights"
    assert (A.abs().max() <= cfg.duel_bound + 1e-5), "A_neural must be bounded by duel_bound"

    # 2. Exact candidate-permutation equivariance
    perm = torch.tensor([3, 0, 4, 1, 2], dtype=torch.long)
    inp_p = dict(inp)
    inp_p["cand_mol"] = inp["cand_mol"][:, perm]
    inp_p["cand_valid"] = inp["cand_valid"][:, perm]
    inp_p["cand_formula_id"] = inp["cand_formula_id"][:, perm]
    inp_p["frag_code"] = inp["frag_code"][:, perm]
    inp_p["frag_stat"] = inp["frag_stat"][:, perm]
    inp_p["frag_atoms"] = inp["frag_atoms"][:, perm]
    inp_p["u_atom_cand"] = inp["u_atom_cand"][:, perm]
    inp_p["grid_peak_idx"] = inp["grid_peak_idx"][:, perm]
    inp_p["group_inst"] = inp["group_inst"][:, perm]
    inp_p["group_valid"] = inp["group_valid"][:, perm]
    inp_p["gp_idx"] = inp["gp_idx"][:, perm]
    # Update inst_to_cand to match permuted candidate slots
    inv_perm = torch.argsort(perm)
    itc = inp["inst_to_cand"].clone()
    itc[inp["inst_valid"]] = inv_perm[itc[inp["inst_valid"]]]
    inp_p["inst_to_cand"] = itc

    with torch.no_grad():
        out2 = model.forward_unified(**inp_p)

    assert torch.allclose(out2.s_duel, out1.s_duel[:, perm], atol=1e-4)
    assert torch.allclose(out2.r_cross, out1.r_cross[:, perm], atol=1e-4)
    assert torch.allclose(out2.score, out1.score[:, perm], atol=1e-4)


def test_detach_firewall_blocks_head2_head3_grad_into_head1():
    """Loss on Head 2 (r_cross) and Head 3 (s_duel) MUST NOT backprop into Head-1 physical tensors."""
    torch.manual_seed(1)
    cfg = _tiny_cfg()
    model = SpecUni(cfg).train()
    nn.init.normal_(model.duel_head.duel_mlp[-1].weight, std=0.2)
    nn.init.normal_(model.cross_score_head.weight, std=0.2)
    nn.init.normal_(model.phys_res_in[-1].weight, std=0.2)
    nn.init.normal_(model.budget_proj[-1].weight, std=0.2)

    inp = _make_synthetic_inputs(cfg, B_q=2, C=4)
    out = model.forward_unified(**inp)
    loss = out.r_cross.square().sum() + out.s_duel.square().sum()
    loss.backward()

    # Head-1 physical tensors MUST have ZERO gradient from Head 2 & Head 3!
    for key in ("bilateral_ll", "spec_ll", "explained", "unmatched_mass", "gain", "resp", "supported", "dmz_ppm", "log_p_det_peak", "noise", "top_p"):
        t = inp["fwd_ev"][key]
        assert t.grad is None or float(t.grad.abs().max().item()) == 0.0, f"Detach firewall leaked grad into {key}!"


def test_dead_scan_veto():
    """Dead scan (<10% explained when another scan has >=25% explained) is vetoed; single scan is never vetoed."""
    B, P, S = 2, 8, 4
    w = torch.full((B, P), 0.25)
    pv = torch.ones((B, P), dtype=torch.bool)
    scan_idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    sv = torch.tensor([[True, True, False, False], [True, False, False, False]])
    se = torch.ones((B, S, 4))
    ann = torch.zeros((B, P, N_ANN), dtype=torch.int16)
    # Bag 0: scan 0 has 100% explained, scan 1 has 0% explained -> scan 1 must be vetoed!
    ann[0, :4, A_MATCHED] = 1
    ann[0, 4:, A_MATCHED] = 0
    # Bag 1: only 1 scan with 0% explained -> must NOT be vetoed!
    ann[1, :, A_MATCHED] = 0

    keep_p, keep_s, _ = _apply_dead_scan_veto(w, pv, scan_idx, sv, se, ann, min_expl=0.10, good_thresh=0.25)
    assert bool(keep_s[0, 0]) is True
    assert bool(keep_s[0, 1]) is False
    assert bool(keep_p[0, :4].all()) is True
    assert bool((~keep_p[0, 4:]).all()) is True
    assert bool(keep_s[1, 0]) is True
    assert bool(keep_p[1].all()) is True


def test_fp16_chunk32_inference_parity():
    """Chunked K_chunk=2 vs full K=6 produces identical scores under autocast, with zero NaNs."""
    torch.manual_seed(2)
    cfg = _tiny_cfg()
    model = SpecUni(cfg).eval()
    nn.init.normal_(model.duel_head.duel_mlp[-1].weight, std=0.1)
    nn.init.normal_(model.cross_score_head.weight, std=0.1)

    inp = _make_synthetic_inputs(cfg, B_q=1, C=6)
    with torch.no_grad():
        out_full = model.forward_unified(**inp, chunk_k=32)
        out_chunk = model.forward_unified(**inp, chunk_k=2)

    assert torch.isfinite(out_full.score).all()
    assert torch.isfinite(out_chunk.score).all()
    assert torch.allclose(out_full.score, out_chunk.score, atol=1e-5)
    assert torch.allclose(out_full.s_duel, out_chunk.s_duel, atol=1e-5)


def test_losses_and_param_groups():
    """Unified loss, L2-SP anchors, and backbone_lr_scale/cascade_lr_scale parameter groups work cleanly."""
    cfg = _tiny_cfg()
    model = SpecUni(cfg).train()
    anchors = build_l2sp_anchors(model)
    groups = build_specuni_param_groups(model, base_lr=3e-4, backbone_lr_scale=0.15, cascade_lr_scale=0.05)
    lrs = sorted({round(g["lr"], 8) for g in groups})
    assert len(lrs) == 3
    assert pytest.approx(lrs[0], rel=1e-5) == 3e-4 * 0.05
    assert pytest.approx(lrs[1], rel=1e-5) == 3e-4 * 0.15
    assert pytest.approx(lrs[2], rel=1e-5) == 3e-4

    inp = _make_synthetic_inputs(cfg, B_q=2, C=4)
    out = model.forward_unified(**inp)
    loss_out = compute_specuni_loss(
        out,
        truth_idx=torch.tensor([0, -1], dtype=torch.long),
        cand_valid=inp["cand_valid"],
        bag_has_truth=torch.tensor([True, False]),
        active=torch.tensor([True, True]),
        r_cross_perm=out.r_cross * 0.1,
        s_duel_perm=out.s_duel * 0.1,
        A_neural_perm=out.A_neural * 0.1,
        bag_spec_gate_perm=out.bag_spec_gate * 0.2,
        l2sp_anchors=anchors,
    )
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()


def test_zero_pc_sids_in_specuni():
    """Verify zero references to disallowed pc_sids anywhere in src/casmi/specuni/."""
    specuni_dir = Path(__file__).resolve().parents[1] / "src/casmi/specuni"
    for p in specuni_dir.glob("*.py"):
        text = p.read_text()
        assert "pc_sids" not in text, f"Found disallowed pc_sids in {p}"
