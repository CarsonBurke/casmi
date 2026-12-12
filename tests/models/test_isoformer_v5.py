"""Unit tests for IsoFormer Stage 3 v5 (`IntensityPhysics` + `LibraryDonorReadout` direct logit & aux CE)."""

from __future__ import annotations

import math

import pytest
import torch

from casmi.isoformer.intensity import (
    IntensityPhysics,
    _ctx_fractional_rank,
    _leave_one_out_max,
    compute_inst_peak_arrays,
    compute_peak_physics_features,
    compute_scan_distribution_stats,
)
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES, LibraryDonorReadout, LibraryEvidence
from casmi.isoformer.loss import intensity_aux_loss, library_aux_loss
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni.readout import responsibilities
from tests.models.test_isoformer import _randomize_zero_inits, _tiny_cfg, _toy_inputs


def _make_evidence(
    B: int = 2, K: int = 6, P: int = 8, R_peak: int = 2, R_donor: int = 6, *, flash: bool = True, seed: int = 11
) -> LibraryEvidence:
    g = torch.Generator().manual_seed(seed)
    peak = torch.rand((B, P, R_peak, PEAK_FEATURES), generator=g) * 0.5
    peak_valid = torch.rand((B, P, R_peak), generator=g) > 0.3
    peak_valid[:, 0, 0] = True
    direct = peak_valid & (torch.rand((B, P, R_peak), generator=g) > 0.4)
    donor = torch.rand((B, R_donor, DONOR_FEATURES), generator=g) * 0.9
    donor[:, :, 3] = (torch.rand((B, R_donor), generator=g) - 0.5) * 0.5
    donor[:, :, 4] = (torch.rand((B, R_donor), generator=g) > 0.5).float()
    pair = torch.rand((B, K, R_donor, PAIR_FEATURES), generator=g)
    pair[..., 1:] = torch.randint(-3, 4, (B, K, R_donor, PAIR_FEATURES - 1), generator=g).float()
    same_key = torch.zeros((B, K, R_donor), dtype=torch.bool)
    same_key[0, 1, 0] = True
    donor_valid = torch.ones((B, R_donor), dtype=torch.bool)
    donor_valid[:, -1] = False
    fl = torch.rand((B, R_donor), generator=g) * 0.95 if flash else None
    smk = same_key.clone() if flash else None
    if smk is not None:
        smk[1, 2, 3] = True
    return LibraryEvidence(
        peak=peak,
        peak_valid=peak_valid,
        direct=direct,
        donor=donor,
        pair=pair,
        same_key=same_key,
        donor_valid=donor_valid,
        flash_entropy=fl,
        same_metric_key=smk,
    )


def test_intensity_physics_unexplained_peak_and_double_count_invariants():
    """Verify unexplained peaks never get high p_expl, multi-peak double-counting clamps missing_mass >= 0,
    and JSD / TV / Bhattacharyya are exact and finite."""
    bb, bag = _toy_inputs(B_q=2, K=5, P=8, seed=19)
    # Attach realistic large positive peak_evidence_offset (+14.0) to catch the rp.log_mass==0 bug!
    Pu = bb.gate.shape[0]
    bb = bb._replace(peak_evidence_offset=torch.full((Pu,), 14.0))
    rp = responsibilities(bb.table, bb.peak_w.shape[0], bb.row_state.shape[0])
    log_p_hat, p_hat_raw, d_odds, p_expl = compute_inst_peak_arrays(bb, bb.table, rp)

    unexpl = rp.n_edges == 0
    assert unexpl.any(), "fixture must contain at least one unexplained peak"
    assert (d_odds[unexpl] == -30.0).all()
    assert (p_expl[unexpl] == 0.0).all()
    assert (p_hat_raw[unexpl] == 0.0).all()
    assert torch.isfinite(log_p_hat).all() and torch.isfinite(d_odds).all()

    # Force multi-peak double counting: set p_hat_raw = 0.8 on every peak so sum p_hat > 1.0!
    p_hat_hi = torch.full_like(p_hat_raw, 0.8)
    p_expl_hi = torch.full_like(p_expl, 0.95)
    S_all = bag.all_scan_valid.shape[1]
    inst_for_all = torch.zeros((2, 5, S_all), dtype=torch.int64)
    rho_all = torch.full((2, S_all), 1.0 / S_all)
    cand_dist, core = compute_scan_distribution_stats(
        bb, p_hat_hi, p_expl_hi, inst_for_all, bag.all_scan_valid, bag.all_scan_ll,
        rho_all, bag.cand_valid, bag.ctx_mask,
    )
    assert torch.isfinite(cand_dist).all() and torch.isfinite(core).all()
    # missing_mass (col 1 of core) must be clamped to >= 0.0 (never negative!)
    assert (core[..., 1] >= 0.0).all() and (core[..., 1] <= 1.0).all()
    # explained_prob, bhatt, jsd_sim, tv_sim, lin_expl, lin_unexpl, lin_bhatt in [0, 1]
    for col in (0, 2, 3, 4, 7, 8, 9):
        assert (core[..., col] >= 0.0).all() and (core[..., col] <= 1.0).all()

    # Exact additive-bias invariance of ll_veto & ll_spread (cols 7, 8 of core)
    b_c = torch.randn((2, 5, 1)) * 12.0
    cand_dist_shift, core_shift = compute_scan_distribution_stats(
        bb, p_hat_hi, p_expl_hi, inst_for_all, bag.all_scan_valid, bag.all_scan_ll + b_c,
        rho_all, bag.cand_valid, bag.ctx_mask,
    )
    assert torch.allclose(cand_dist, cand_dist_shift, atol=1e-5)
    assert torch.allclose(core, core_shift, atol=1e-5)


def test_leave_one_out_and_rank_k_equivariance_and_tail_decoy_immunity():
    """Verify leave-one-out max and continuous ctx rank are K-equivariant (even under ties) and tail-decoy immune."""
    B, K, P = 2, 6, 4
    val = torch.tensor(
        [
            [[5.0, 5.0, 1.0, 2.0], [5.0, 1.0, 4.0, 2.0], [3.0, 2.0, 4.0, 2.0], [1.0, 0.0, 0.0, 0.0], [9.0, 9.0, 9.0, 9.0], [8.0, 8.0, 8.0, 8.0]],
            [[2.0, 3.0, 4.0, 5.0], [4.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0], [0.0, 0.0, 0.0, 0.0], [7.0, 7.0, 7.0, 7.0], [6.0, 6.0, 6.0, 6.0]],
        ]
    )
    ctx = torch.tensor([[True, True, True, False, False, False], [True, True, True, False, False, False]])
    ok = torch.ones((B, K, P), dtype=torch.bool)
    in_ctx = ctx[:, :, None] & ok

    top1, best_other, has_other = _leave_one_out_max(val, in_ctx, fill=-30.0)
    rank = _ctx_fractional_rank(val, in_ctx, ok)
    assert has_other.all()
    # Tied top-1 inside ctx (c=0, c=1 at b=0, p=0 both have 5.0): BOTH must see best_other == 5.0!
    assert best_other[0, 0, 0].item() == 5.0 and best_other[0, 1, 0].item() == 5.0
    # Unique top-1 inside ctx (c=0 at b=0, p=1 has 5.0; next in ctx is c=2 with 2.0): c=0 sees 2.0, c=1 sees 5.0!
    assert best_other[0, 0, 1].item() == 2.0 and best_other[0, 1, 1].item() == 5.0
    # Tail decoy outside ctx (c=4 has 9.0): must NOT pollute top1 (still 5.0), and compares against top1=5.0!
    assert top1[0, 0, 0].item() == 5.0 and best_other[0, 4, 0].item() == 5.0

    # Permutation equivariance in K
    perm = torch.tensor([4, 2, 0, 5, 1, 3])
    _, bo_p, _ = _leave_one_out_max(val[:, perm], in_ctx[:, perm], fill=-30.0)
    rk_p = _ctx_fractional_rank(val[:, perm], in_ctx[:, perm], ok[:, perm])
    assert torch.allclose(bo_p, best_other[:, perm])
    assert torch.allclose(rk_p, rank[:, perm])

    # Tail-decoy immunity: mutating non-ctx candidates (c=4, 5) cannot move ctx candidates (c=0..2)!
    val_mut = val.clone()
    val_mut[:, 4:] = -100.0
    _, bo_m, _ = _leave_one_out_max(val_mut, in_ctx, fill=-30.0)
    rk_m = _ctx_fractional_rank(val_mut, in_ctx, ok)
    assert torch.allclose(bo_m[:, :3], best_other[:, :3])
    assert torch.allclose(rk_m[:, :3], rank[:, :3])


def test_v5_zero_init_step0_parity_and_gradients():
    """Enabling intensity_physics + library_direct_logit gives exact step-0 parity with Stage 3 v3/v4 and clean grads."""
    bb, bag = _toy_inputs(B_q=2, K=6, P=8, seed=31)
    Pu = bb.gate.shape[0]
    bb = bb._replace(peak_evidence_offset=torch.full((Pu,), 10.0))
    S_all = bag.all_scan_valid.shape[1]
    bag = bag._replace(
        cand_formula_id=torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2]]),
        inst_for_all=torch.zeros((2, 6, S_all), dtype=torch.int64),
        peak_evidence_offset=torch.full((2, 8), 10.0),
    )
    ev = _make_evidence(B=2, K=6, P=8, R_peak=2, R_donor=6, flash=True)

    base_cfg = IsoFormerConfig(
        **{
            **_tiny_cfg(comparative=True).__dict__,
            "use_absent_head": True,
            "use_fit_summary": True,
            "library_analog": True,
            "library_donor_readout": True,
            "library_flash_analog": True,
            "library_dropout": 0.0,
        }
    )
    v5_cfg = IsoFormerConfig(**{**base_cfg.__dict__, "intensity_physics": True, "library_direct_logit": True})

    torch.manual_seed(0)
    m_base = IsoFormer(base_cfg).eval()
    _randomize_zero_inits(m_base)
    m_v5 = IsoFormer(v5_cfg).eval()
    # Load base weights into v5; new v5 zero-init output layers must give exact step-0 parity!
    missing, unexpected = m_v5.load_state_dict(m_base.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith(("intensity_physics.", "library_donor.direct_", "library_donor.absent_lib_", "library_donor.log_tau_")) for k in missing)

    out_base = m_base(bb, bag, library_features=ev)
    out_v5 = m_v5(bb, bag, library_features=ev)
    assert torch.allclose(out_v5.score, out_base.score, atol=1e-5)
    assert torch.allclose(out_v5.z_absent, out_base.z_absent, atol=1e-5)
    assert out_v5.lib_out is not None and out_v5.lib_out.s_analog is not None

    # No-library path (e.g. table_perm) must set r_lib == 0 and lib_out is None
    out_nolib = m_v5(bb, bag, library_features=None)
    assert out_nolib.lib_out is None
    assert torch.allclose(out_nolib.score, m_base(bb, bag, library_features=None).score, atol=1e-5)

    # Active-query compaction parity (explicit active_rows=[0] exercises the sparse scatter path for lib_out & s_int)
    cv_dead = bag.cand_valid.clone()
    cv_dead[1] = False
    bag_dead = bag._replace(cand_valid=cv_dead)
    out_comp = m_v5(bb, bag_dead, library_features=ev, active_rows=torch.tensor([0]))
    assert torch.allclose(out_comp.score[0], out_v5.score[0], atol=1e-5)
    assert (out_comp.score[1] == 0.0).all()
    assert out_comp.lib_out is not None and not out_comp.lib_out.has_analog[1].item()
    assert out_comp.s_int is not None and torch.allclose(out_comp.s_int[0], out_v5.s_int[0], atol=1e-5)
    assert (out_comp.s_int[1] == 0.0).all()

    # End-to-end backward pass including library_aux_loss and intensity_aux_loss
    m_v5.train()
    _randomize_zero_inits(m_v5)
    m_v5.intensity_physics.direct_int_scale.data.fill_(0.2)
    out_tr = m_v5(bb, bag, library_features=ev)
    truth_idx = torch.tensor([1, 0], dtype=torch.int64)
    has_truth = torch.tensor([True, True])
    active = torch.tensor([True, True])
    tau_a = torch.exp(m_v5.library_donor.log_tau_analog)
    tau_e = torch.exp(m_v5.library_donor.log_tau_exact)
    tau_i = torch.exp(m_v5.intensity_physics.log_tau_int)
    l_aux = library_aux_loss(
        out_tr.lib_out.s_analog, out_tr.lib_out.s_exact,
        out_tr.lib_out.has_analog, out_tr.lib_out.has_exact,
        bag.cand_valid, truth_idx, has_truth, active, tau_analog=tau_a, tau_exact=tau_e,
    )
    l_int = intensity_aux_loss(out_tr.s_int, bag.cand_valid, truth_idx, has_truth, active, tau_int=tau_i)
    loss = out_tr.score.square().mean() + out_tr.z_absent.square().mean() + 0.3 * l_aux + 0.25 * l_int
    loss.backward()
    assert m_v5.intensity_physics.peak_to_stream[-1].weight.grad.abs().sum() > 0
    assert m_v5.intensity_physics.peak_readout_proj.weight.grad.abs().sum() > 0
    assert m_v5.intensity_physics.cand_dist_proj[-1].weight.grad.abs().sum() > 0
    assert m_v5.intensity_physics.direct_int_head[-1].weight.grad.abs().sum() > 0
    assert m_v5.intensity_physics.direct_int_scale.grad is not None and torch.isfinite(m_v5.intensity_physics.direct_int_scale.grad)
    assert m_v5.intensity_physics.log_tau_int.grad is not None and torch.isfinite(m_v5.intensity_physics.log_tau_int.grad)
    assert m_v5.library_donor.direct_gate[-1].weight.grad.abs().sum() > 0
    assert m_v5.library_donor.direct_analog_head[-1].weight.grad.abs().sum() > 0
    assert m_v5.library_donor.log_tau_analog.grad is not None and torch.isfinite(m_v5.library_donor.log_tau_analog.grad)


def test_library_direct_logit_s1_no_self_key_leak_and_post_dropout_aux_masking():
    """Query-wide s1 must be invariant to same_metric_key, and library_aux_loss must return 0 when post-dropout empty."""
    B, K, P = 2, 5, 6
    ev = _make_evidence(B=B, K=K, P=P, R_peak=2, R_donor=5, flash=True, seed=7)
    mod = LibraryDonorReadout(d_model=32, d_lib=16, n_heads=4, dropout=0.0, flash_analog=True, direct_logit=True).eval()
    peak_valid = torch.ones((B, P), dtype=torch.bool)
    cand_valid = torch.ones((B, K), dtype=torch.bool)
    ctx_mask = torch.ones((B, K), dtype=torch.bool)
    w_peak = torch.full((B, P), 1.0 / P)

    out1 = mod.forward_detailed(ev, peak_valid, cand_valid, ctx_mask, w_peak)
    # Toggle same_metric_key on top donor (col 0): query-wide s1 (q_conf[:, 0]) MUST NOT change!
    smk2 = ev.same_metric_key.clone()
    smk2[:, :, 0] = True
    out2 = mod.forward_detailed(ev._replace(same_metric_key=smk2), peak_valid, cand_valid, ctx_mask, w_peak)
    assert torch.allclose(out1.q_conf[:, 0], out2.q_conf[:, 0])

    # Post-dropout masking: if has_analog & has_exact are all False, library_aux_loss must be exact 0.0
    zero_aux = library_aux_loss(
        out1.s_analog, out1.s_exact,
        torch.zeros(B, dtype=torch.bool), torch.zeros(B, dtype=torch.bool),
        cand_valid, torch.tensor([0, 1]), torch.tensor([True, True]), torch.tensor([True, True]),
    )
    assert zero_aux.item() == 0.0


def test_stage3_v5_legacy_receipt_omits_disabled_flags():
    """Disabled Stage 3 v5 flags must be omitted from signed receipts to preserve exact legacy compatibility."""
    from casmi.isoformer import train_s3

    c0 = train_s3.Stage3TrainConfig()
    opt0 = train_s3._stage3_optimizer_config(c0)
    assert "intensity_physics" not in opt0
    assert "int_aux_weight" not in opt0
    assert "library_direct_logit" not in opt0
    assert "lib_aux_weight" not in opt0
    assert "s3_ll_att_weight" not in opt0
    assert "s3_ll_att_scale" not in opt0
    assert "s2_every" not in opt0

    c5 = train_s3.Stage3TrainConfig(
        intensity_physics=True, int_aux_weight=0.25, library_direct_logit=True, lib_aux_weight=0.30,
        s3_ll_att_weight=0.50, s3_ll_att_scale=0.30, s2_every=2,
    )
    opt5 = train_s3._stage3_optimizer_config(c5)
    assert opt5["intensity_physics"] is True
    assert opt5["int_aux_weight"] == 0.25
    assert opt5["library_direct_logit"] is True
    assert opt5["lib_aux_weight"] == 0.30
    assert opt5["s3_ll_att_weight"] == 0.50
    assert opt5["s3_ll_att_scale"] == 0.30
    assert opt5["s2_every"] == 2


def test_stage3_soft_ll_attenuation_unstarves_close_isomers_without_waking_wrong_formula():
    """Soft ll attenuation boosts gradient on close in-sample isomers while keeping wrong-formula rivals suppressed."""
    from casmi.isoformer.loss import stage3_bag_loss

    # Candidate 0 = truth (+4 nat ahead of close isomer cand 1; +40 nat ahead of wrong-formula cand 2)
    ll = torch.tensor([[0.0, -4.0, -40.0]])
    r0 = torch.zeros((1, 3), requires_grad=True)
    r1 = torch.zeros((1, 3), requires_grad=True)
    z_abs = torch.tensor([-10.0])
    cv = torch.ones((1, 3), dtype=torch.bool)
    truth = torch.tensor([0])
    has_t = torch.tensor([True])
    act = torch.tensor([True])

    lo_base = stage3_bag_loss(ll + r0, z_abs, cv, truth, has_t, act, absent_bce_weight=0.0, r_iso=r0)
    lo_base.total.backward()
    lo_att = stage3_bag_loss(
        ll + r1, z_abs, cv, truth, has_t, act, absent_bce_weight=0.0, r_iso=r1,
        ll_weighted=ll, ll_att_weight=0.5, ll_att_scale=0.30,
    )
    lo_att.total.backward()
    # Close isomer (col 1) receives much larger gradient under soft attenuation, while wrong-formula (col 2) stays ~0!
    assert r1.grad[0, 1].item() > 5.0 * r0.grad[0, 1].item()
    assert r1.grad[0, 2].item() < 1e-4
