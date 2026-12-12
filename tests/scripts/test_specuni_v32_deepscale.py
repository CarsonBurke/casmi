"""Focused unit tests for `SpecUni v32-DeepScale`:
1. `detach_fwd_from_list=False` flows discriminative `L_list` gradients into Head-1 (`ll_fwd`),
   while `detach_fwd_from_list=True` blocks them.
2. Shift-invariant `ll_fwd_perm` SwapGuard loss (`fwd_perm_weight > 0`, `off_weight=0.0`) flows
   anti-prior gradients into `ll_fwd_perm` and is 100% invariant to arbitrary constant shifts
   (preserving generative log-likelihood calibration).
3. Whole-bag `bag_ce_drop_prob` masks ALL scans of dropped bags consistently across Head-1 and
   Head-2/3 during `model.train()`, and is a 0-ULP no-op during `model.eval()`.
4. `su32_*` pure-physics columns are accepted by `Clean Slim-Stack Issuer v2.1` allowlist.
"""

from __future__ import annotations

import torch

from casmi.specuni.data import _apply_spec_bag_ce_dropout
from casmi.specuni.losses import compute_specuni_loss, r_cross_swapguard_loss
from casmi.specuni.model import SpecUniOut
from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col


def _make_dummy_out(B: int = 4, C: int = 6, *, requires_grad: bool = True) -> SpecUniOut:
    torch.manual_seed(42)
    ll_fwd = (torch.randn(B, C) - 8.0).requires_grad_(requires_grad)
    r_cross = (torch.randn(B, C) * 0.5).requires_grad_(requires_grad)
    s_duel = (torch.randn(B, C) * 0.5).requires_grad_(requires_grad)
    score = ll_fwd + r_cross + s_duel
    score_fwd_detached = ll_fwd.detach() + r_cross + s_duel
    return SpecUniOut(
        score=score,
        ll_fwd=ll_fwd,
        ll_ion=torch.zeros(B, C),
        r_cross=r_cross,
        s_duel=s_duel,
        A_neural=torch.zeros(B, C, C, requires_grad=requires_grad),
        bag_spec_gate=torch.full((B,), 0.8, requires_grad=requires_grad),
        z_absent=torch.zeros(B, requires_grad=requires_grad),
        p_absent=torch.full((B,), 0.5),
        h_cand=torch.zeros(B, C, 8),
        explained_bag=torch.zeros(B, C),
        unmatched_bag=torch.zeros(B, C),
        rel_logit=None,
        lib_out=None,
        bilateral_ll_inst=None,
        theta_ion=None,
        score_fwd_detached=score_fwd_detached,
    )


def test_detach_fwd_from_list_grad_flow() -> None:
    B, C = 4, 6
    truth_idx = torch.zeros(B, dtype=torch.long)
    cand_valid = torch.ones(B, C, dtype=torch.bool)
    bag_has_truth = torch.ones(B, dtype=torch.bool)
    active = torch.ones(B, dtype=torch.bool)

    # detach_fwd_from_list=True blocks L_list grad into ll_fwd (absent_weight=0 isolates L_list)
    out_det = _make_dummy_out(B, C)
    loss_det = compute_specuni_loss(
        out_det,
        truth_idx=truth_idx,
        cand_valid=cand_valid,
        bag_has_truth=bag_has_truth,
        active=active,
        absent_weight=0.0,
        bilat_gen_weight=0.0,
        s3_perm_weight=0.0,
        duel_null_weight=0.0,
        detach_fwd_from_list=True,
    )
    loss_det.total.backward()
    assert out_det.ll_fwd.grad is None or float(out_det.ll_fwd.grad.abs().max()) == 0.0
    assert out_det.r_cross.grad is not None and float(out_det.r_cross.grad.abs().max()) > 1e-4

    # detach_fwd_from_list=False flows L_list grad directly into ll_fwd
    out_live = _make_dummy_out(B, C)
    loss_live = compute_specuni_loss(
        out_live,
        truth_idx=truth_idx,
        cand_valid=cand_valid,
        bag_has_truth=bag_has_truth,
        active=active,
        absent_weight=0.0,
        bilat_gen_weight=0.0,
        s3_perm_weight=0.0,
        duel_null_weight=0.0,
        detach_fwd_from_list=False,
    )
    loss_live.total.backward()
    assert out_live.ll_fwd.grad is not None
    assert float(out_live.ll_fwd.grad.abs().max()) > 1e-4


def test_ll_fwd_perm_shift_invariance_and_grad() -> None:
    B, C = 4, 6
    truth_idx = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    cand_valid = torch.ones(B, C, dtype=torch.bool)
    bag_has_truth = torch.ones(B, dtype=torch.bool)
    active = torch.ones(B, dtype=torch.bool)

    out1 = _make_dummy_out(B, C)
    ll_p1 = (out1.ll_fwd.detach() * 0.6 + torch.randn(B, C) * 0.2).requires_grad_(True)
    loss1 = compute_specuni_loss(
        out1,
        truth_idx=truth_idx,
        cand_valid=cand_valid,
        bag_has_truth=bag_has_truth,
        active=active,
        ll_fwd_perm=ll_p1,
        absent_weight=0.0,
        bilat_gen_weight=0.0,
        s3_perm_weight=0.0,
        fwd_perm_weight=0.45,
        duel_null_weight=0.0,
        detach_fwd_from_list=True,
    )
    assert loss1.l_fwd_perm is not None and float(loss1.l_fwd_perm.item()) > 0.0
    loss1.l_fwd_perm.backward()
    g1 = ll_p1.grad.clone()
    assert float(g1.abs().max()) > 1e-4

    # Shifting ll_fwd_perm by an arbitrary per-bag constant (-50.0) must leave loss & grad IDENTICAL!
    out2 = _make_dummy_out(B, C)
    ll_p2 = (ll_p1.detach() - 50.0).requires_grad_(True)
    loss2 = r_cross_swapguard_loss(
        out2.ll_fwd,
        ll_p2,
        cand_valid,
        truth_idx,
        bag_has_truth,
        active,
        off_weight=0.0,
    )
    loss2.backward()
    g2 = ll_p2.grad.clone()
    assert torch.allclose(loss1.l_fwd_perm.detach(), loss2.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-5)


def test_bag_ce_dropout_consistency_and_eval_invariance() -> None:
    B, S, P = 3, 2, 4
    n_u = B * S
    bag_scans = torch.arange(n_u, dtype=torch.long).reshape(B, S)
    bag_s_valid = torch.ones(B, S, dtype=torch.bool)
    scan_idx = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]], dtype=torch.long)
    peak_valid = torch.ones(B, P, dtype=torch.bool)
    spec_batch = {
        "s_ce": torch.full((B, S, 1), 30.0),
        "ce": torch.full((B, P, 1), 30.0),
        "scan_idx": scan_idx,
        "peak_valid": peak_valid,
    }

    # Drop entire bag 1 (scans 2 and 3), keep bags 0 and 2 intact
    drop_bag = torch.tensor([False, True, False])
    sv_r_m = (bag_s_valid & drop_bag[:, None]).to(torch.int32)
    bag_drop_cnt = torch.zeros(n_u, dtype=torch.int32)
    bag_drop_cnt.scatter_add_(0, bag_scans.reshape(-1), sv_r_m.reshape(-1))
    drop_u = bag_drop_cnt > 0

    dropped = _apply_spec_bag_ce_dropout(spec_batch, drop_u, bag_scans, bag_s_valid, n_u)
    assert torch.isnan(dropped["s_ce"][1]).all()
    assert torch.isnan(dropped["ce"][1]).all()
    assert torch.isfinite(dropped["s_ce"][0]).all() and torch.isfinite(dropped["s_ce"][2]).all()
    assert torch.isfinite(dropped["ce"][0]).all() and torch.isfinite(dropped["ce"][2]).all()

    # Eval mode passes drop_u=None -> 0-ULP no-op
    untouched = _apply_spec_bag_ce_dropout(spec_batch, None, bag_scans, bag_s_valid, n_u)
    assert torch.equal(untouched["s_ce"], spec_batch["s_ce"])
    assert torch.equal(untouched["ce"], spec_batch["ce"])


def test_su32_allowlist_in_clean_slim_issuer() -> None:
    for col in ("su32_score", "su32_ll_fwd", "su32_r_cross", "su32_s_duel"):
        assert is_allowed_extra_physics_col(col, slim_engines=True)
    assert not is_allowed_extra_physics_col("su32_prior_leak", slim_engines=True)


def test_build_libopen2_epoch_h2_alias_closure(monkeypatch) -> None:
    from pathlib import Path

    import numpy as np
    import polars as pl

    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo_root))
    from scripts.forward_v6.build_libopen2_epoch import filter_clean_libopen2_structures

    # Row 0: H2-dropped (ketone tautomer of 2-pyridone) with train_ik14s alias "ALIASKEY000001"
    # Row 1: Not masked by h2_drop, different key, but key matches Row 0's train_ik14s -> MUST BE DROPPED
    # Row 2: Not masked by h2_drop, different key, but SMILES is enol tautomer (same canonical metric_key as Row 0) -> MUST BE DROPPED
    # Row 3: Clean unrelated molecule (caffeine) -> MUST SURVIVE
    st = pl.DataFrame(
        {
            "mol_id": [0, 1, 2, 3],
            "key": ["H2DROPKEY00000", "ALIASKEY000001", "TAUTKEY0000002", "RYYVLZVUVIJVGH"],
            "smiles": [
                "O=c1cccc[nH]1",  # 2-pyridone (ketone)
                "CCO",  # ethanol, but key collides with H2 train_ik14s alias
                "Oc1ccccn1",  # 2-hydroxypyridine (enol tautomer of 2-pyridone!)
                "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
            ],
            "mass": [95.037, 46.042, 95.037, 194.080],
            "train_ik14s": [["ALIASKEY000001"], [], [], []],
        }
    )
    h2_drop = np.asarray([True, False, False, False], dtype=np.bool_)
    clean, stats = filter_clean_libopen2_structures(st, h2_drop, set(), set(), workers=1)
    assert clean["mol_id"].to_list() == [3]
    assert stats["n_clean_owners"] == 1
    assert stats["n_alias_dropped_post_mask"] >= 1
