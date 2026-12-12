"""Unit tests for E2E-v2 opt-in stepped-CE multi-energy readout (`fast_v2_step_e3` & `fast_v2_step_e3_nan`)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from casmi.isoformer.model import IsoFormerOut
from casmi.isoformer.tta import E2E_TTA_MODES, E2EViewSpec, score_e2e_tta_prod_v1, transform_ce_slots


def _dummy_out(score: torch.Tensor, ll: torch.Tensor, r_iso: torch.Tensor) -> IsoFormerOut:
    B, _K = score.shape
    return IsoFormerOut(
        score=score,
        ll_weighted=ll,
        w_eff=torch.ones_like(score),
        r_iso=r_iso,
        w_ll=torch.ones((B,), dtype=torch.float32),
        peak_grounding=None,
        z_absent=torch.zeros((B,), dtype=torch.float32),
        lib_out=None,
        s_int=None,
        gen_loss=None,
        s_con=None,
        s_con_perm=None,
        r_iso_perm=None,
        perm_cols=None,
    )


def _run_mocked(s_ce: torch.Tensor, all_slot: torch.Tensor, all_valid: torch.Tensor, mode: str, perm: list[int] | None = None):
    """Run score_e2e_tta_prod_v1 with deterministic mocked view evaluators to verify exact algebra & invariance."""
    B_q = int(all_slot.shape[0])
    K = 6
    cand_valid = torch.ones((B_q, K), dtype=torch.bool)
    cand_valid[:, -1] = False  # test masked trailing slot

    base_scores = {
        "stock": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.1,
        "step_e0": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.2 + 1.0,
        "step_e1": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.3 + 2.0,
        "step_e2": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.4 + 3.0,
        "step_nan": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.15 - 0.5,
        "step_low_pi": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.25 + 0.5,
        "grass_soft_01": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.05 + 0.2,
        "llonly_sig3_ppmm2": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.11 + 0.7,
        "llonly_grass_soft_01_sig3_ppmm2": torch.arange(B_q * K, dtype=torch.float32).view(B_q, K) * 0.09 + 0.3,
    }
    if perm is not None:
        idx = torch.tensor(perm, dtype=torch.long)
        cand_valid = cand_valid[:, idx]
        base_scores = {k: v[:, idx] for k, v in base_scores.items()}

    scache = SimpleNamespace(
        v_base={"s_ce": s_ce},
        q_index={"u_valid": torch.ones((s_ce.shape[0],), dtype=torch.bool)},
    )
    pre = SimpleNamespace(all_slot=all_slot, all_valid=all_valid)
    anchor = SimpleNamespace(cand_valid=cand_valid)
    called_views: list[str] = []

    def _fake_encode(*args, **kwargs):
        return scache

    def _fake_capture(*args, **kwargs):
        return anchor

    def _fake_eval_view(_net, _model, _sc, _sh, _hits, _pre, view: E2EViewSpec, **kwargs):
        called_views.append(view.name)
        sc = base_scores[view.name]
        out = _dummy_out(sc, sc * 0.5, sc * 0.5)
        return out, (SimpleNamespace() if kwargs.get("return_backbone_ll") else None)

    def _fake_eval_ll(_net, _sc, _anc, _sh, _hits, view: E2EViewSpec, **kwargs):
        called_views.append(view.name)
        sc = base_scores[view.name]
        return sc, sc * 0.5

    with (
        patch("casmi.isoformer.tta.encode_e2e_structure", side_effect=_fake_encode),
        patch("casmi.isoformer.tta.capture_stock_anchor", side_effect=_fake_capture),
        patch("casmi.isoformer.tta.evaluate_e2e_view", side_effect=_fake_eval_view),
        patch("casmi.isoformer.tta.evaluate_e2e_ll_only_view", side_effect=_fake_eval_ll),
    ):
        res = score_e2e_tta_prod_v1(None, None, {}, None, 4, pre, enabled=True, mode=mode)
    return res, base_scores, cand_valid, called_views


def test_stepped_ce_modes_exact_algebra_and_nonstepped_parity():
    # Batch with 3 queries: q0=stepped [20,40,60], q1=single [40], q2=NaN
    s_ce = torch.tensor(
        [
            [20.0, 40.0, 60.0],
            [40.0, math.nan, math.nan],
            [math.nan, math.nan, math.nan],
        ],
        dtype=torch.float32,
    )
    all_slot = torch.tensor([[0], [1], [2]], dtype=torch.long)
    all_valid = torch.ones((3, 1), dtype=torch.bool)

    res_fv1, base, cv, _ = _run_mocked(s_ce, all_slot, all_valid, "fast_v1")
    res_e3, _, _, views_e3 = _run_mocked(s_ce, all_slot, all_valid, "fast_v2_step_e3")
    res_e3n, _, _, views_e3n = _run_mocked(s_ce, all_slot, all_valid, "fast_v2_step_e3_nan")

    # Non-stepped queries (q1 single-CE and q2 CE=NaN) must be 0.0 ULP bit-identical to fast_v1!
    for res in (res_e3, res_e3n):
        assert torch.equal(res.score[1:], res_fv1.score[1:])
        assert torch.equal(res.ll_weighted[1:], res_fv1.ll_weighted[1:])
        assert torch.equal(res.r_iso[1:], res_fv1.r_iso[1:])

    # Stepped query q0 must equal exact uniform 3-energy / 4-way average!
    exp_e3 = ((base["step_e0"][0] + base["step_e1"][0] + base["step_e2"][0]) / 3.0) * cv[0].float()
    exp_e3n = (0.25 * (base["step_e0"][0] + base["step_e1"][0] + base["step_e2"][0] + base["step_nan"][0])) * cv[0].float()
    assert torch.allclose(res_e3.score[0], exp_e3, atol=1e-6, rtol=0.0)
    assert torch.allclose(res_e3n.score[0], exp_e3n, atol=1e-6, rtol=0.0)
    assert "step_low_pi" not in views_e3
    assert "step_nan" not in views_e3
    assert "step_nan" in views_e3n


def test_stepped_only_batch_skips_unused_llonly_views():
    s_ce = torch.tensor([[20.0, 40.0, 60.0]], dtype=torch.float32)
    all_slot = torch.tensor([[0]], dtype=torch.long)
    all_valid = torch.ones((1, 1), dtype=torch.bool)
    _, _, _, views_e3 = _run_mocked(s_ce, all_slot, all_valid, "fast_v2_step_e3")
    assert "llonly_sig3_ppmm2" not in views_e3
    assert "llonly_grass_soft_01_sig3_ppmm2" not in views_e3
    assert views_e3 == ["stock", "step_e0", "step_e1", "step_e2"]


def test_stepped_ce_modes_candidate_permutation_invariance():
    s_ce = torch.tensor([[20.0, 40.0, 60.0], [30.0, math.nan, math.nan]], dtype=torch.float32)
    all_slot = torch.tensor([[0], [1]], dtype=torch.long)
    all_valid = torch.ones((2, 1), dtype=torch.bool)
    perm = [3, 0, 5, 2, 1, 4]
    idx = torch.tensor(perm, dtype=torch.long)
    for mode in E2E_TTA_MODES:
        r0, _, _, _ = _run_mocked(s_ce, all_slot, all_valid, mode)
        rp, _, _, _ = _run_mocked(s_ce, all_slot, all_valid, mode, perm=perm)
        assert torch.equal(rp.score, r0.score[:, idx])
        assert torch.equal(rp.ll_weighted, r0.ll_weighted[:, idx])
        assert torch.equal(rp.r_iso, r0.r_iso[:, idx])


def test_transform_ce_slots_step_idx_preserves_nonstepped_and_orders_energies():
    s_ce = torch.tensor([[60.0, 20.0, 40.0], [35.0, math.nan, math.nan]], dtype=torch.float32)
    u_valid = torch.tensor([True, True])
    for j, expected in [(0, 20.0), (1, 40.0), (2, 60.0)]:
        out = transform_ce_slots(s_ce, u_valid, ce_mode="step_idx", ce_value=float(j))
        assert float(out[0, 0]) == expected
        assert torch.isnan(out[0, 1]) and torch.isnan(out[0, 2])
        # Single-CE scan must be untouched
        assert float(out[1, 0]) == 35.0
        assert torch.isnan(out[1, 1]) and torch.isnan(out[1, 2])


def test_unknown_tta_mode_raises():
    s_ce = torch.tensor([[20.0, 40.0, 60.0]], dtype=torch.float32)
    all_slot = torch.tensor([[0]], dtype=torch.long)
    all_valid = torch.ones((1, 1), dtype=torch.bool)
    with pytest.raises(ValueError, match="unknown E2E-TTA mode"):
        _run_mocked(s_ce, all_slot, all_valid, "nonexistent_mode")


def test_two_energy_stepped_scan_does_not_double_second_energy():
    # Batch with ONLY a 2-energy stepped scan [20, 60] (no 3rd CE): must average only {e0, e1} (+ nan), NOT double e1!
    s_ce = torch.tensor([[20.0, 60.0, math.nan]], dtype=torch.float32)
    all_slot = torch.tensor([[0]], dtype=torch.long)
    all_valid = torch.ones((1, 1), dtype=torch.bool)

    res_e3, base, cv, views_e3 = _run_mocked(s_ce, all_slot, all_valid, "fast_v2_step_e3")
    res_e3n, _, _, views_e3n = _run_mocked(s_ce, all_slot, all_valid, "fast_v2_step_e3_nan")

    assert views_e3 == ["stock", "step_e0", "step_e1"]  # step_e2 skipped!
    assert views_e3n == ["stock", "step_e0", "step_e1", "step_nan"]
    exp_2 = (0.5 * (base["step_e0"][0] + base["step_e1"][0])) * cv[0].float()
    exp_2n = ((base["step_e0"][0] + base["step_e1"][0] + base["step_nan"][0]) / 3.0) * cv[0].float()
    assert torch.allclose(res_e3.score[0], exp_2, atol=1e-6, rtol=0.0)
    assert torch.allclose(res_e3n.score[0], exp_2n, atol=1e-6, rtol=0.0)


def test_padded_inactive_rows_do_not_trigger_unused_views():
    # q0 is active stepped [20, 40, 60]; q1 is an inactive padded dummy row (all_valid=False, cand_valid=False).
    s_ce = torch.tensor([[20.0, 40.0, 60.0], [math.nan, math.nan, math.nan]], dtype=torch.float32)
    all_slot = torch.tensor([[0], [1]], dtype=torch.long)
    all_valid = torch.tensor([[True], [False]], dtype=torch.bool)
    B_q, K = 2, 4
    cand_valid = torch.tensor([[True, True, True, False], [False, False, False, False]], dtype=torch.bool)
    called: list[str] = []

    scache = SimpleNamespace(v_base={"s_ce": s_ce}, q_index={"u_valid": torch.tensor([True, False])})
    pre = SimpleNamespace(all_slot=all_slot, all_valid=all_valid, active_rows=torch.tensor([0], dtype=torch.long))
    anchor = SimpleNamespace(cand_valid=cand_valid)

    def _fake_view(_n, _m, _sc, _sh, _h, _p, view: E2EViewSpec, **kw):
        called.append(view.name)
        sc = torch.ones((B_q, K), dtype=torch.float32)
        return _dummy_out(sc, sc, sc), (SimpleNamespace() if kw.get("return_backbone_ll") else None)

    def _fake_ll(_n, _sc, _a, _sh, _h, view: E2EViewSpec, **kw):
        called.append(view.name)
        return torch.ones((B_q, K)), torch.ones((B_q, K))

    with (
        patch("casmi.isoformer.tta.encode_e2e_structure", return_value=scache),
        patch("casmi.isoformer.tta.capture_stock_anchor", return_value=anchor),
        patch("casmi.isoformer.tta.evaluate_e2e_view", side_effect=_fake_view),
        patch("casmi.isoformer.tta.evaluate_e2e_ll_only_view", side_effect=_fake_ll),
    ):
        score_e2e_tta_prod_v1(None, None, {}, None, 4, pre, enabled=True, mode="fast_v2_step_e3")

    # Padded dummy row q1 must NOT trigger llonly_sig3_ppmm2 or llonly_grass_soft_01_sig3_ppmm2!
    assert called == ["stock", "step_e0", "step_e1", "step_e2"]


def test_pre_none_derives_per_query_stepped_flags_from_anchor():
    # q0 uses stepped slot 0 [20, 40, 60], q1 uses single-CE slot 1 [40]: pre=None must separate them per query!
    s_ce = torch.tensor([[20.0, 40.0, 60.0], [40.0, math.nan, math.nan]], dtype=torch.float32)
    B_q, K = 2, 3
    cand_valid = torch.ones((B_q, K), dtype=torch.bool)
    # Instance 0 -> slot 0 (stepped), Instance 1 -> slot 1 (single-CE)
    inst_spec = torch.tensor([0, 1], dtype=torch.long)
    inst_for_all = torch.tensor([[[0], [0], [0]], [[1], [1], [1]]], dtype=torch.long)
    has_all = torch.ones((B_q, K, 1), dtype=torch.bool)
    scache = SimpleNamespace(
        v_base={"s_ce": s_ce},
        batch_base={"inst_spec": inst_spec},
        q_index={"u_valid": torch.tensor([True, True])},
    )
    anchor = SimpleNamespace(cand_valid=cand_valid, inst_for_all=inst_for_all, has_all=has_all)
    scores = {
        "stock": torch.zeros((B_q, K)),
        "step_e0": torch.full((B_q, K), 1.0),
        "step_e1": torch.full((B_q, K), 2.0),
        "step_e2": torch.full((B_q, K), 3.0),
        "llonly_sig3_ppmm2": torch.full((B_q, K), 10.0),
        "llonly_grass_soft_01_sig3_ppmm2": torch.full((B_q, K), 20.0),
    }

    def _fake_view(_n, _m, _sc, _sh, _h, _p, view: E2EViewSpec, **kw):
        sc = scores[view.name]
        return _dummy_out(sc, sc, sc), (SimpleNamespace() if kw.get("return_backbone_ll") else None)

    def _fake_ll(_n, _sc, _a, _sh, _h, view: E2EViewSpec, **kw):
        return scores[view.name], scores[view.name]

    with (
        patch("casmi.isoformer.tta.encode_e2e_structure", return_value=scache),
        patch("casmi.isoformer.tta.capture_stock_anchor", return_value=anchor),
        patch("casmi.isoformer.tta.evaluate_e2e_view", side_effect=_fake_view),
        patch("casmi.isoformer.tta.evaluate_e2e_ll_only_view", side_effect=_fake_ll),
    ):
        res = score_e2e_tta_prod_v1(None, None, {}, None, 4, None, enabled=True, mode="fast_v2_step_e3")

    # q0 gets (1+2+3)/3 = 2.0; q1 gets 0.5*(10+20) = 15.0 (NOT treated as stepped!)
    assert torch.allclose(res.score[0], torch.full((K,), 2.0))
    assert torch.allclose(res.score[1], torch.full((K,), 15.0))
