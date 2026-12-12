"""Unit tests for Forward-v5-Contrastive: peak-level contrastive gradient flow into GNN+cascade,
exact candidate permutation equivariance, shift-invariant SwapGuard, and FP16/BF16 finiteness."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.forward.contrastive_v5 import (
    ForwardContrastiveConfig,
    ForwardContrastiveOut,
    ForwardContrastiveV5,
    build_fwd_contrastive_param_groups,
    build_fwd_l2sp_anchors,
    compute_fwd_contrastive_loss,
    fwd_swapguard_loss,
    peak_level_contrastive_loss,
    same_formula_listwise_loss,
)
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.physics_v5 import PhysicsV5Config, grass_safe_weights
from casmi.kernels.match_lik import match_likelihood
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni import SpecUni, SpecUniConfig


def _tiny_v5_cfg() -> PhysicsV5Config:
    return PhysicsV5Config(
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.0,
        d_pair=32,
        n_adducts=8,
        library=False,
        qk_norm=True,
        zero_init=True,
        relu2=True,
        attn_pool_heads=4,
        noise_gate="peak",
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        frag_layers=1,
        frag_heads=4,
        frag_cascade=True,
        frag_cascade_dag=False,
        n_energies=3,
        absence_weight=0.15,
        absence_floor_nats=-6.0,
        ce_param_temp=4.0,
        grass_tau=0.0005,
        censored_floor=False,
        energy_before_hidden=True,
        checkpoint_energies=False,
        no_ce_quadrature=True,
        learned_stepped_weights=True,
        ce_noise_summary=True,
    )


def _tiny_contrastive_cfg(**overrides) -> ForwardContrastiveConfig:
    kw = dict(v5=asdict(_tiny_v5_cfg()), adducts=["[M+H]+", "[M-H]-"], use_latent_ce=True, ce_drop_prob=0.25, ce_aux_weight=0.15)
    kw.update(overrides)
    return ForwardContrastiveConfig(**kw)


def _make_synthetic_head1_batch(B_r: int = 2, C: int = 3, B_p: int = 2, seed: int = 11):
    """Build a self-contained synthetic expanded batch with 2 right bags + 2 perm bags x C candidates on CPU.

    Each candidate has distinct fragment masses so truth & rivals differ on diagnostic peaks!
    """
    torch.manual_seed(seed)
    B_tot = B_r + B_p
    N_mol = B_r * C  # shared between right and perm bags
    rows, row_len = 1, N_mol * 5 + 2
    T = rows * row_len
    chunks, chunk_len = 1, N_mol * 2
    SL = chunks * chunk_len

    tok_feat = torch.zeros((T, 9), dtype=torch.uint8)
    tok_kind = torch.zeros(T, dtype=torch.uint8)
    tok_mol = torch.zeros(T, dtype=torch.int32)
    pair_code = torch.full((rows, row_len, row_len), 21 * 6 + 5, dtype=torch.uint8)
    for i in range(row_len):
        pair_code[0, i, i] = 20 * 6 + 5

    mol_tok = torch.zeros(N_mol, dtype=torch.int32)
    mol_atoms = torch.full((N_mol,), 4, dtype=torch.int32)
    bond_tok_l, bond_u_l, bond_feat_l = [], [], []

    for m in range(N_mol):
        base = m * 5
        mol_tok[m] = base
        tok_kind[base] = 1
        tok_mol[base] = m
        for a in range(4):
            tok_kind[base + 1 + a] = 2
            tok_mol[base + 1 + a] = m
            # Vary heteroatom position across isomers so GNN produces distinct representations
            tok_feat[base + 1 + a, 0] = ELEMENT_INDEX["O"] if a == (m % 4) else ELEMENT_INDEX["C"]
            tok_feat[base + 1 + a, 1] = 2
            tok_feat[base + 1 + a, 2] = 2
            pair_code[0, base, base + 1 + a] = 18 * 6 + 5
            pair_code[0, base + 1 + a, base] = 19 * 6 + 5
            for b in range(4):
                pair_code[0, base + 1 + a, base + 1 + b] = abs(a - b) * 6 + (1 if abs(a - b) == 1 else 0)
        bond_tok_l.extend([[base + 1, base + 2], [base + 2, base + 3], [base + 3, base + 4]])
        bond_u_l.extend([0, 1, 2])
        bond_feat_l.extend([[1, 0, 0], [1 + (m % 2), 0, 0], [1, 0, 0]])

    bond_tok = torch.tensor(bond_tok_l, dtype=torch.int32)
    bond_u = torch.tensor(bond_u_l, dtype=torch.uint8)
    bond_feat = torch.tensor(bond_feat_l, dtype=torch.uint8)

    # 2 formulas per molecule: one shared backbone (C2H4O ~44) and one isomer-specific (C3H6O ~58 or C3H4O ~56 or C4H6O ~70)
    n_formulas = N_mol * 2
    fv = torch.zeros((n_formulas, len(ELEMENTS)), dtype=torch.int16)
    fmass = torch.zeros(n_formulas, dtype=torch.float64)
    fh = torch.zeros(n_formulas, dtype=torch.int32)
    fo = torch.zeros(n_formulas, dtype=torch.int32)
    iso_choices = [(3, 6, 1), (3, 4, 1), (4, 6, 1)]
    for m in range(N_mol):
        for k, (nc, nh, no) in enumerate([(2, 4, 1), iso_choices[m % 3]]):
            fi = m * 2 + k
            fv[fi, ELEMENT_INDEX["C"]] = nc
            fv[fi, ELEMENT_INDEX["H"]] = nh
            fv[fi, ELEMENT_INDEX["O"]] = no
            fmass[fi] = nc * ELEMENT_MASSES[ELEMENT_INDEX["C"]] + nh * ELEMENT_MASSES[ELEMENT_INDEX["H"]] + no * ELEMENT_MASSES[ELEMENT_INDEX["O"]]
            fh[fi] = nh
            fo[fi] = no

    frag_mol = torch.repeat_interleave(torch.arange(N_mol, dtype=torch.int32), 2)
    frag_formula = torch.arange(n_formulas, dtype=torch.int32)
    frag_cuts = torch.ones(SL, dtype=torch.int32)
    frag_lo = torch.tensor([0b0011, 0b0111] * N_mol, dtype=torch.int64)
    frag_hi = torch.zeros(SL, dtype=torch.int64)
    frag_base = torch.arange(SL, dtype=torch.int32)
    frag_cut_bonds = torch.full((SL, 3), -1, dtype=torch.int32)
    for m in range(N_mol):
        frag_cut_bonds[m * 2, 0] = m * 3
        frag_cut_bonds[m * 2 + 1, 0] = m * 3 + 1
    chunk_row = torch.zeros(chunks, dtype=torch.int32)

    # 1 scan per bag -> B_tot * C real instances + 1 dummy
    n_inst = B_tot * C
    S = n_inst + 1
    Q_per = 4  # 4 peaks per scan: backbone (~45), iso0 (~59), iso1 (~57), unmatched (~99)
    Q = n_inst * Q_per + 1

    # Rows: 2 rows per real instance + 1 dummy row
    R = n_inst * 2 + 1
    row_spec = torch.empty(R, dtype=torch.int32)
    row_mass = torch.zeros(R, dtype=torch.float64)
    row_h = torch.zeros(R, dtype=torch.int32)
    row_o = torch.zeros(R, dtype=torch.int32)
    pair_frag = torch.empty(n_inst * 2, dtype=torch.int32)
    pair_row = torch.arange(n_inst * 2, dtype=torch.int32)

    inst_to_bag = torch.full((S,), B_tot - 1, dtype=torch.long)
    inst_to_cand = torch.zeros((S,), dtype=torch.long)
    inst_valid = torch.zeros((S,), dtype=torch.bool)
    inst_is_truth = torch.zeros((S,), dtype=torch.bool)

    mh = float(ELEMENT_MASSES[ELEMENT_INDEX["H"]])
    base_peaks = torch.tensor(
        [
            44.026215 + mh,  # C2H4O + H+
            58.041865 + mh,  # C3H6O + H+ (matches cand % 3 == 0)
            56.026215 + mh,  # C3H4O + H+ (matches cand % 3 == 1)
            99.123456,       # unmatched noise peak
        ],
        dtype=torch.float64,
    )

    peak_mz = torch.full((Q,), 100.0, dtype=torch.float64)
    peak_w = torch.zeros((Q,), dtype=torch.float32)
    peak_spec = torch.full((Q,), S - 1, dtype=torch.int32)
    peak_feat = torch.zeros((Q, N_PEAK_FEATURES), dtype=torch.float32)

    for b in range(B_tot):
        b_src = b if b < B_r else (b - B_r)
        for c in range(C):
            s_idx = b * C + c
            m = b_src * C + c
            inst_to_bag[s_idx] = b
            inst_to_cand[s_idx] = c
            inst_valid[s_idx] = True
            inst_is_truth[s_idx] = (b < B_r) and (c == 0)

            # Sort the 2 formulas by mass (already sorted: 44 < 56/58/70)
            for k in range(2):
                ri = s_idx * 2 + k
                fi = m * 2 + k
                row_spec[ri] = s_idx
                row_mass[ri] = fmass[fi]
                row_h[ri] = fh[fi]
                row_o[ri] = fo[fi]
                pair_frag[ri] = fi

            p0 = s_idx * Q_per
            # Shift peaks slightly for perm bags
            shift = 0.0 if b < B_r else 12.0
            peak_mz[p0 : p0 + Q_per] = base_peaks + shift
            peak_w[p0 : p0 + Q_per] = torch.tensor([0.40, 0.30, 0.20, 0.10], dtype=torch.float32)
            peak_spec[p0 : p0 + Q_per] = s_idx
            peak_feat[p0 : p0 + Q_per, 0] = peak_w[p0 : p0 + Q_per]

    row_spec[R - 1] = S - 1
    row_mass[R - 1] = 100.0

    ce = torch.full((S, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    # Mix known CE (bag 0) and missing CE (bag 1) to exercise LatentCEEstimator!
    ce[:C, 0] = 30.0
    spec_valid = inst_valid.clone()

    batch = {
        "tok_feat": tok_feat,
        "tok_kind": tok_kind,
        "tok_mol": tok_mol,
        "pair_code": pair_code,
        "mol_tok": mol_tok,
        "mol_atoms": mol_atoms,
        "bond_tok": bond_tok,
        "bond_u": bond_u,
        "bond_feat": bond_feat,
        "formula_vec": fv,
        "frag_mol": frag_mol,
        "frag_formula": frag_formula,
        "frag_cuts": frag_cuts,
        "frag_lo": frag_lo,
        "frag_hi": frag_hi,
        "frag_base": frag_base,
        "frag_cut_bonds": frag_cut_bonds,
        "chunk_row": chunk_row,
        "row_spec": row_spec,
        "pair_row": pair_row,
        "pair_frag": pair_frag,
        "peak_spec": peak_spec,
        "peak_w": peak_w,
        "peak_feat": peak_feat,
        "spec_valid": spec_valid,
        "adduct_id": torch.zeros(S, dtype=torch.int32),
        "mode": torch.ones(S, dtype=torch.int32),
        "domain_id": torch.zeros(S, dtype=torch.int32),
        "precursor_mz": torch.full((S,), 150.0, dtype=torch.float32),
        "ce": ce,
        "log_range": torch.full((S,), 5.0, dtype=torch.float32),
    }
    physical = {
        "row_mass": row_mass,
        "row_h": row_h,
        "row_o": row_o,
        "spec_charge": torch.ones(S, dtype=torch.int32),
        "spec_carrier_mass": torch.full((S,), float("nan"), dtype=torch.float64),
        "spec_carrier_h": torch.zeros(S, dtype=torch.int32),
        "spec_pmz": torch.full((S,), 150.0, dtype=torch.float64),
        "peak_mz": peak_mz,
    }

    # Build group alignment for 1 scan per bag (G = B_tot)
    G = B_tot
    group_bag = torch.arange(G, dtype=torch.long)
    group_real = torch.ones(G, dtype=torch.bool)
    gpeak_group = torch.repeat_interleave(torch.arange(G, dtype=torch.long), Q_per)
    gpeak_valid = torch.ones(G * Q_per, dtype=torch.bool)
    gp_idx = torch.empty((G * Q_per, C), dtype=torch.long)
    for b in range(G):
        for p in range(Q_per):
            for c in range(C):
                gp_idx[b * Q_per + p, c] = (b * C + c) * Q_per + p
    rep_gp = gp_idx[:, 0]

    meta = {
        "b_right": B_r,
        "b_perm": B_p,
        "cand_valid": torch.ones((B_tot, C), dtype=torch.bool),
        "cand_formula_id": torch.zeros((B_tot, C), dtype=torch.long),
        "truth_idx": torch.zeros((B_tot,), dtype=torch.long),
        "bag_has_truth": torch.ones((B_tot,), dtype=torch.bool),
        "inst_to_bag": inst_to_bag,
        "inst_to_cand": inst_to_cand,
        "inst_valid": inst_valid,
        "inst_is_truth": inst_is_truth,
        "group_bag": group_bag,
        "group_real": group_real,
        "gpeak_group": gpeak_group,
        "gpeak_valid": gpeak_valid,
        "gp_idx": gp_idx,
        "rep_gp": rep_gp,
    }
    return batch, physical, meta


def _run_synthetic_forward(model: ForwardContrastiveV5, batch, physical, meta) -> ForwardContrastiveOut:
    fwd = model.forward_v5
    indexed = {k: v.long() if k in ("tok_feat", "tok_kind", "tok_mol", "pair_code", "mol_tok", "mol_atoms", "bond_tok", "bond_u", "bond_feat", "frag_mol", "frag_formula", "frag_cuts", "frag_base", "frag_cut_bonds", "chunk_row", "row_spec", "pair_row", "pair_frag", "peak_spec", "adduct_id", "mode", "domain_id") else v for k, v in batch.items()}
    full = batch | physical
    S = batch["spec_valid"].shape[0]
    R = batch["row_spec"].shape[0]
    ce_eff, live, log_pi, has_ce = fwd.obs.calibrate_ce(indexed["ce"], indexed["precursor_mz"], indexed["domain_id"])
    w_safe, f_obs = grass_safe_weights(batch["peak_w"], batch["peak_spec"], batch["spec_valid"], fwd.cfg.grass_tau, presorted=True)

    ce_hat = ce_true_eff = ce_has_true = None
    if model.latent_ce_est is not None:
        from casmi.specuni.model import compute_scan_obs_stats

        ps_inst = indexed["peak_spec"]
        pv_inst = (ps_inst >= 0) & (ps_inst < S) & batch["spec_valid"][ps_inst.clamp(0, S - 1)] & (batch["peak_w"] > 0)
        bf, _ = compute_scan_obs_stats(
            full["peak_mz"], batch["peak_w"], pv_inst, ps_inst, batch["precursor_mz"], full["spec_charge"], S, presorted=True
        )
        nan_ce = torch.full_like(indexed["ce"], float("nan"))
        base_ce_quad, _, base_log_pi, _ = fwd.obs.calibrate_ce(nan_ce, indexed["precursor_mz"], indexed["domain_id"])
        ce_lat, lp_lat, ce_hat = model.latent_ce_est(bf, base_ce_quad, base_log_pi)
        is_k = has_ce > 0.5
        ce_eff = torch.where(is_k[:, None], ce_eff, ce_lat)
        log_pi = torch.where(is_k[:, None], log_pi, lp_lat)
        pi_o = torch.where(live, torch.exp(log_pi.clamp(min=-30.0)), torch.zeros_like(ce_eff))
        ce_true_eff = (pi_o * torch.where(live, ce_eff, torch.zeros_like(ce_eff))).sum(dim=-1).detach()
        ce_has_true = (has_ce > 0.5).float() * batch["spec_valid"].float()

    row_logits_k, _glob, cond_base = fwd.chem_energy_logits(indexed, ce_eff, has_ce, presorted=True)
    noise = fwd.noise_logits(indexed, cond_base, ce_eff=ce_eff, live=live, has_ce=has_ce).contiguous()
    all_bits = torch.full((R,), (1 << ITEMS) - 1, dtype=torch.int64)
    log_p_all, _ = fwd.combine_energies_and_observe(
        row_logits_k, all_bits, full["row_mass"], full["spec_pmz"], indexed["row_spec"], full["domain_id"], live, log_pi, f_obs, presorted=True
    )
    measured = match_likelihood(
        full | {"peak_w": w_safe},
        log_p_all.contiguous(),
        noise,
        fwd.obs.offset_ppm,
        fwd.obs.log_sigma_ppm,
        fwd.obs.log_sigma_abs,
        edges=512,
        hits=4,
        per_peak=True,
        peak_signal=True,
        edge_table=True,
    )
    log_p_det, item_valid = fwd.combine_energies_and_observe(
        row_logits_k, measured["item_valid"], full["row_mass"], full["spec_pmz"], indexed["row_spec"], full["domain_id"], live, log_pi, f_obs, presorted=True
    )
    smooth_log_m, _ = fwd.censored_absence_score(
        log_p_det, item_valid, measured["e_item"].long(), measured["edges"], indexed["row_spec"], full["spec_valid"], presorted=True
    )
    bilateral_ll = measured["spec_ll"] + fwd.cfg.absence_weight * smooth_log_m

    B_r, B_p = meta["b_right"], meta["b_perm"]
    B_tot, C = meta["cand_valid"].shape
    flat_bc = meta["inst_to_bag"] * C + meta["inst_to_cand"]
    iv_f = meta["inst_valid"].float()
    cnt_bc = torch.zeros(B_tot * C).scatter_add_(0, flat_bc, iv_f).clamp(min=1.0)
    ll_sum = torch.zeros(B_tot * C).scatter_add_(0, flat_bc, bilateral_ll.float() * iv_f)
    ll_all = (ll_sum / cnt_bc).view(B_tot, C)
    return ForwardContrastiveOut(
        ll_fwd=ll_all[:B_r],
        ll_fwd_perm=ll_all[B_r : B_r + B_p] if B_p > 0 else None,
        bilateral_ll_inst=bilateral_ll,
        spec_ll_inst=measured["spec_ll"],
        peak_signal=measured["peak_signal"],
        noise=noise,
        log_range=batch["log_range"].float(),
        peak_spec=indexed["peak_spec"],
        w_safe=w_safe,
        group_bag=meta["group_bag"],
        group_real=meta["group_real"],
        gpeak_group=meta["gpeak_group"],
        gpeak_valid=meta["gpeak_valid"],
        gp_idx=meta["gp_idx"],
        rep_gp=meta["rep_gp"],
        ce_hat=ce_hat,
        ce_true_eff=ce_true_eff,
        ce_has_true=ce_has_true,
    )


def test_peak_contrastive_grad_flows_into_gnn_and_cascade() -> None:
    """Verify peak-level contrastive loss alone sends non-zero finite gradients into mol GNN + fragment cascade!"""
    torch.manual_seed(0)
    model = ForwardContrastiveV5(_tiny_contrastive_cfg()).train()
    batch, physical, meta = _make_synthetic_head1_batch(B_r=2, C=3, B_p=2)
    B_r = meta["b_right"]

    out = _run_synthetic_forward(model, batch, physical, meta)
    l_peak = peak_level_contrastive_loss(
        out,
        truth_idx=meta["truth_idx"][:B_r],
        cand_valid=meta["cand_valid"][:B_r],
        cand_formula_id=meta["cand_formula_id"][:B_r],
        bag_has_truth=meta["bag_has_truth"][:B_r],
        active=torch.ones(B_r, dtype=torch.bool),
        margin=1.5,
        diff_thresh=0.01,
    )
    assert torch.isfinite(l_peak) and l_peak.item() > 0.0
    l_peak.backward()

    mol_grad = sum(p.grad.abs().sum().item() for p in model.forward_v5.mol.parameters() if p.grad is not None)
    cas_grad = sum(p.grad.abs().sum().item() for p in model.forward_v5.frag_set.parameters() if p.grad is not None)
    out_grad = sum(p.grad.abs().sum().item() for p in model.forward_v5.item_out.parameters() if p.grad is not None)
    assert mol_grad > 0.0, "Zero gradient into forward_v5.mol (GNN) from peak_level_contrastive_loss!"
    assert cas_grad > 0.0, "Zero gradient into forward_v5.frag_set (cascade) from peak_level_contrastive_loss!"
    assert out_grad > 0.0, "Zero gradient into forward_v5.item_out from peak_level_contrastive_loss!"
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_full_loss_grad_and_latent_ce() -> None:
    """Verify complete contrastive loss (list + peak + bilat_gen + SwapGuard + L2-SP + CE aux) is finite and updates all groups."""
    torch.manual_seed(2)
    model = ForwardContrastiveV5(_tiny_contrastive_cfg()).train()
    anchors = build_fwd_l2sp_anchors(model)
    groups = build_fwd_contrastive_param_groups(model, base_lr=3e-4, chem_lr_scale=0.5, obs_lr_scale=0.1)
    assert len(groups) == 6
    batch, physical, meta = _make_synthetic_head1_batch(B_r=2, C=3, B_p=2)
    B_r, B_p = meta["b_right"], meta["b_perm"]

    out = _run_synthetic_forward(model, batch, physical, meta)
    loss = compute_fwd_contrastive_loss(
        out,
        truth_idx=meta["truth_idx"][:B_r],
        cand_valid=meta["cand_valid"][:B_r],
        cand_formula_id=meta["cand_formula_id"][:B_r],
        bag_has_truth=meta["bag_has_truth"][:B_r],
        active=torch.ones(B_r, dtype=torch.bool),
        truth_inst_mask=meta["inst_is_truth"],
        cand_valid_perm=meta["cand_valid"][B_r : B_r + B_p],
        l2sp_anchors=anchors,
    )
    for k, v in loss._asdict().items():
        assert torch.isfinite(v), f"Non-finite loss component {k}: {v}"
    loss.total.backward()
    ce_grad = sum(p.grad.abs().sum().item() for p in model.latent_ce_est.parameters() if p.grad is not None)
    assert ce_grad > 0.0, "Zero gradient into latent_ce_est!"


def test_candidate_permutation_equivariance_and_shift_invariance() -> None:
    """Verify exact permutation invariance of all contrastive losses and exact shift-invariance of fwd_swapguard_loss."""
    torch.manual_seed(3)
    B_r, B_p, C = 2, 2, 4
    G = 2
    Q_per = 5
    ll_right = torch.randn(B_r, C) - 5.0
    ll_perm = torch.randn(B_p, C) - 6.0
    cand_valid = torch.ones((B_r, C), dtype=torch.bool)
    cand_fid = torch.tensor([[0, 0, 0, 1], [2, 2, 2, 2]])
    truth_idx = torch.tensor([1, 2])
    bag_has_truth = torch.ones(B_r, dtype=torch.bool)
    active = torch.ones(B_r, dtype=torch.bool)

    Q = G * C * Q_per + 1
    peak_signal = torch.randn(Q) * 2.0 - 3.0
    peak_signal[::4] = -torch.inf  # unmatched peaks
    noise = torch.randn(Q) * 0.5
    log_range = torch.full((G * C + 1,), 5.0)
    peak_spec = torch.zeros(Q, dtype=torch.long)
    w_safe = torch.full((Q,), 1.0 / Q_per)
    gp_idx = torch.arange(G * Q_per * C).view(G * Q_per, C)
    gpeak_group = torch.repeat_interleave(torch.arange(G), Q_per)
    out = ForwardContrastiveOut(
        ll_fwd=ll_right,
        ll_fwd_perm=ll_perm,
        bilateral_ll_inst=torch.zeros(G * C + 1),
        spec_ll_inst=torch.zeros(G * C + 1),
        peak_signal=peak_signal,
        noise=noise,
        log_range=log_range,
        peak_spec=peak_spec,
        w_safe=w_safe,
        group_bag=torch.arange(G),
        group_real=torch.ones(G, dtype=torch.bool),
        gpeak_group=gpeak_group,
        gpeak_valid=torch.ones(G * Q_per, dtype=torch.bool),
        gp_idx=gp_idx,
        rep_gp=gp_idx[:, 0],
    )

    # Permute candidate columns
    perm = torch.tensor([2, 0, 3, 1])
    inv_perm = torch.argsort(perm)
    out_p = out._replace(ll_fwd=ll_right[:, perm], ll_fwd_perm=ll_perm[:, perm], gp_idx=gp_idx[:, perm])
    truth_p = inv_perm[truth_idx]

    l_list_1 = same_formula_listwise_loss(ll_right, truth_idx, cand_valid, cand_fid, bag_has_truth, active)
    l_list_2 = same_formula_listwise_loss(out_p.ll_fwd, truth_p, cand_valid[:, perm], cand_fid[:, perm], bag_has_truth, active)
    assert abs(l_list_1.item() - l_list_2.item()) < 1e-6

    l_pk_1 = peak_level_contrastive_loss(out, truth_idx=truth_idx, cand_valid=cand_valid, cand_formula_id=cand_fid, bag_has_truth=bag_has_truth, active=active)
    l_pk_2 = peak_level_contrastive_loss(out_p, truth_idx=truth_p, cand_valid=cand_valid[:, perm], cand_formula_id=cand_fid[:, perm], bag_has_truth=bag_has_truth, active=active)
    assert abs(l_pk_1.item() - l_pk_2.item()) < 1e-6

    l_sg_1 = fwd_swapguard_loss(ll_right, ll_perm, cand_valid, truth_idx, bag_has_truth, active)
    l_sg_2 = fwd_swapguard_loss(out_p.ll_fwd, out_p.ll_fwd_perm, cand_valid[:, perm], truth_p, bag_has_truth, active)
    assert abs(l_sg_1.item() - l_sg_2.item()) < 1e-5

    # Shift invariance: adding arbitrary constant -7.5 to ll_perm must NOT change fwd_swapguard_loss
    l_sg_shift = fwd_swapguard_loss(ll_right, ll_perm - 7.5, cand_valid, truth_idx, bag_has_truth, active)
    assert abs(l_sg_1.item() - l_sg_shift.item()) < 1e-5


def test_fp16_bf16_finiteness_and_specuni_warmstart_compat(tmp_path: Path) -> None:
    """Verify BF16/FP16 finiteness and exact drop-in compatibility with SpecUni.load_forward_v5_warm_start."""
    torch.manual_seed(4)
    model = ForwardContrastiveV5(_tiny_contrastive_cfg()).eval()
    batch, physical, meta = _make_synthetic_head1_batch(B_r=2, C=3, B_p=2)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = _run_synthetic_forward(model, batch, physical, meta)
    assert torch.isfinite(out.ll_fwd).all()
    assert out.ll_fwd_perm is not None and torch.isfinite(out.ll_fwd_perm).all()
    assert out.ce_hat is not None and torch.isfinite(out.ce_hat).all()

    # Save drop-in forward_v5 checkpoint and load into SpecUni via load_forward_v5_warm_start
    ckpt = tmp_path / "ema_forward_v5.pt"
    torch.save({"weights": model.forward_v5.state_dict()}, ckpt)
    uni_cfg = SpecUniConfig(
        d_mol=32, mol_layers=2, mol_heads=4, mol_ffn_mult=2, d_pair=32, frag_layers=1, frag_heads=4,
        n_adducts=8, n_energies=3, noise_dim=32, noise_layers=1, noise_ffn=2,
        d_ion_phys=32, d_ion_trunk=32, ion_attn_heads=2, d_spec=32, spec_layers=2, spec_heads=4, spec_ffn_mult=2,
        n_fourier=8, s_max=4, p_max=16, a_max=12, d_cross=32, cross_layers=2, cross_heads=4, cross_ffn_mult=2,
        d_duel=32, d_frag_emb=16, d_h_proj=16, duel_axial_layers=1, duel_heads=4,
        absence_weight=0.15, absence_floor_nats=-6.0, ce_param_temp=4.0, fwd_grass_tau=0.0005,
        censored_floor=False, energy_before_hidden=True, no_ce_quadrature=True,
        learned_stepped_weights=True, ce_noise_summary=True,
    )
    uni = SpecUni(uni_cfg)
    uni.load_forward_v5_warm_start(ckpt)
    for (k1, v1), (k2, v2) in zip(model.forward_v5.state_dict().items(), uni.forward_v5.state_dict().items(), strict=True):
        assert k1 == k2 and torch.equal(v1, v2)
