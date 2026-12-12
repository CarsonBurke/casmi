"""Unit tests for `SpecUni v34-ZeroCE-PeakDiff` augmentations and fail-closed H2-clean provenance."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from casmi.specuni.data import (  # noqa: E402
    _apply_intensity_warp_gpu,
    _sample_ce_drop_mask,
    apply_single_scan_bag_dropout,
)
from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col  # noqa: E402
from scripts.specuni.run_v33_alias_clean import PINNED_H2_MASK_SHA256  # noqa: E402
from scripts.specuni.run_v34_zeroce_peakdiff import verify_v34_alias_clean_inputs  # noqa: E402


@dataclass
class _DummyShape:
    uspectra: int
    upeaks: int


def test_single_scan_bag_dropout_preserves_1scan_and_drops_multiscan() -> None:
    rng = np.random.default_rng(12345)
    bags = [
        {"bag_id": i, "spectra": [10, 20, 30, 40] if i < 200 else [99]}
        for i in range(250)
    ]
    out0 = apply_single_scan_bag_dropout(bags, 0.0, rng)
    assert all(len(b["spectra"]) == 4 for b in out0[:200])
    assert all(len(b["spectra"]) == 1 for b in out0[200:])

    out_half = apply_single_scan_bag_dropout(bags, 0.40, rng)
    n_dropped = sum(1 for b in out_half[:200] if len(b["spectra"]) == 1)
    assert 55 <= n_dropped <= 105
    assert all(len(b["spectra"]) == 1 and b["spectra"][0] == 99 for b in out_half[200:])
    assert all(b["spectra"][0] in (10, 20, 30, 40) for b in out_half[:200] if len(b["spectra"]) == 1)

    out_all = apply_single_scan_bag_dropout(bags, 1.0, rng)
    assert all(len(b["spectra"]) == 1 for b in out_all)


def test_intensity_warp_gpu_preserves_l1_norm_and_syncs_spec_batch() -> None:
    torch.manual_seed(7)
    s_peaks = torch.tensor([3, 2], dtype=torch.int64)
    p_w = torch.tensor([0.6, 0.3, 0.1, 0.8, 0.2, 0.0], dtype=torch.float32)
    raw = {
        "s_peaks": s_peaks,
        "p_w": p_w.clone(),
        "p_mz": torch.tensor([100.0, 150.0, 200.0, 120.0, 180.0, 0.0], dtype=torch.float64),
        "s_pmz": torch.tensor([250.0, 250.0], dtype=torch.float64),
        "s_charge": torch.tensor([1, 1], dtype=torch.int64),
    }
    shape = _DummyShape(uspectra=2, upeaks=6)
    bag_scans = torch.tensor([[0, 1]], dtype=torch.int64)
    bag_s_valid = torch.tensor([[True, True]], dtype=torch.bool)
    peak_scan_local = torch.tensor([[[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [-1, -1]]], dtype=torch.int64)
    spec_batch = {"w": torch.tensor([[0.6, 0.3, 0.1, 0.8, 0.2, 0.0]], dtype=torch.float32)}

    # Identity when prob=0.0
    raw0, sb0 = _apply_intensity_warp_gpu(
        raw, shape, spec_batch, bag_scans, bag_s_valid, peak_scan_local, prob=0.0
    )
    assert torch.equal(raw0["p_w"], p_w)
    assert sb0 is not None and torch.equal(sb0["w"], spec_batch["w"])

    # Active warp (gamma != 1.0): preserves per-scan sum == 1.0, zero padding, and syncs spec_batch['w']
    raw1, sb1 = _apply_intensity_warp_gpu(
        raw, shape, spec_batch, bag_scans, bag_s_valid, peak_scan_local, prob=1.0, gamma_lo=1.5, gamma_hi=1.6
    )
    assert sb1 is not None
    assert abs(float(raw1["p_w"][:3].sum()) - 1.0) < 1e-5
    assert abs(float(raw1["p_w"][3:5].sum()) - 1.0) < 1e-5
    assert float(raw1["p_w"][5]) == 0.0
    assert not torch.allclose(raw1["p_w"][:3], p_w[:3])
    # Higher gamma sharpens dominant peak
    assert float(raw1["p_w"][0]) > float(p_w[0])
    assert torch.allclose(sb1["w"][0, :5], raw1["p_w"][:5], atol=1e-6)
    assert float(sb1["w"][0, 5]) == 0.0


def test_verify_v34_alias_clean_inputs_fail_closed(tmp_path: Path) -> None:
    v5_dir = tmp_path / "fwd_clean"
    v5_dir.mkdir()
    bb_w = {"mol.global_tok": torch.tensor([1.0, 2.0, 3.0])}
    bb_ckpt = v5_dir / "ema_best.pt"
    torch.save({"weights": bb_w}, bb_ckpt)
    bb_sha = hashlib.sha256(bb_ckpt.read_bytes()).hexdigest()
    (v5_dir / "config.json").write_text(
        json.dumps(
            {
                "lineage": "forward-v6b-9p6m-libopen2-zeroce-v2-clean",
                "audit": {
                    "h2_alias_closure_leak_check": 0,
                    "h2_mask_leak_check": 0,
                    "v4_leak_check": 0,
                    "owner_leak_check": 0,
                    "copy_scan_leak_check": 0,
                    "h2_mask_sha256": PINNED_H2_MASK_SHA256,
                },
            }
        )
    )

    ep_dir = tmp_path / "epoch_v2"
    ep_dir.mkdir()
    (ep_dir / "build_report.json").write_text(
        json.dumps(
            {
                "h2_alias_closure_leak_check": 0,
                "h2_mask_leak_check": 0,
                "v4_leak_check": 0,
                "totals": {"owners": 306710},
            }
        )
    )

    tan_dir = tmp_path / "tan_ep2"
    tan_dir.mkdir()
    (tan_dir / "meta.json").write_text(
        json.dumps(
            {
                "version": "specuni_libopen2_tanimoto_hard_v4h2_k24_v2",
                "n_owners": 302514,
                "v4_leak_check": 0,
                "h2_mask_leak_check": 0,
                "h2_embargo_mask_sha256": PINNED_H2_MASK_SHA256,
            }
        )
    )

    init_ckpt = tmp_path / "v33_ema.pt"
    torch.save({"model": {"forward_v5.mol.global_tok": bb_w["mol.global_tok"].clone()}}, init_ckpt)
    init_sha = hashlib.sha256(init_ckpt.read_bytes()).hexdigest()

    rec = verify_v34_alias_clean_inputs(
        v5_dir,
        "ema_best.pt",
        ep_dir,
        tan_dir,
        init_ckpt,
        expected_v5_sha256=bb_sha,
        expected_init_sha256=init_sha,
    )
    assert rec["epoch_v2_owners"] == 306710
    assert rec["init_provenance"]["forward_v5_tensors_matched"] == 1

    # Fail closed if epoch_v2 has alias leak
    (ep_dir / "build_report.json").write_text(
        json.dumps({"h2_alias_closure_leak_check": 1, "h2_mask_leak_check": 0, "v4_leak_check": 0, "totals": {"owners": 306710}})
    )
    with pytest.raises(ValueError, match="h2_alias_closure_leak_check"):
        verify_v34_alias_clean_inputs(
            v5_dir, "ema_best.pt", ep_dir, tan_dir, init_ckpt, expected_v5_sha256=bb_sha, expected_init_sha256=init_sha
        )


def test_su34_allowlist_in_clean_slim_issuer() -> None:
    for col in ("su34_score", "su34_ll_fwd", "su34_r_cross", "su34_s_duel"):
        assert is_allowed_extra_physics_col(col, slim_engines=True)
    assert not is_allowed_extra_physics_col("su34_prior_leak", slim_engines=True)


def test_free_score_scales_removes_beta_fwd_floor_and_enables_beta_duel() -> None:
    from casmi.specuni.config import SpecUniConfig
    from casmi.specuni.model import SpecUni

    cfg_leg = SpecUniConfig(d_cross=32, cross_layers=1, duel_axial_layers=1, d_duel=32, free_score_scales=False)
    m_leg = SpecUni(cfg_leg)
    assert float(m_leg.beta_fwd.item()) >= 1.0
    assert float(m_leg.beta_duel.item()) == 1.0
    assert m_leg.beta_duel_raw is None

    cfg_free = SpecUniConfig(d_cross=32, cross_layers=1, duel_axial_layers=1, d_duel=32, free_score_scales=True)
    m_free = SpecUni(cfg_free)
    assert 0.30 <= float(m_free.beta_fwd.item()) <= 0.40
    assert 0.95 <= float(m_free.beta_duel.item()) <= 1.05
    assert m_free.beta_duel_raw is not None

    ll = torch.tensor([[2.0, 1.0]])
    ion = torch.zeros_like(ll)
    rc = torch.tensor([[0.5, -0.5]])
    sd = torch.tensor([[0.1, 0.9]])
    cv = torch.tensor([[True, True]])
    sc = m_free.combine_scores(ll, ion, rc, sd, cv)
    loss = sc.sum()
    loss.backward()
    assert m_free.beta_fwd_raw.grad is not None and float(m_free.beta_fwd_raw.grad.abs()) > 0.1
    assert m_free.beta_duel_raw.grad is not None and float(m_free.beta_duel_raw.grad.abs()) > 0.1


def test_mutually_exclusive_ce_drop_mask_rate_within_bounds() -> None:
    torch.manual_seed(20261206)
    B_r = 2000
    S_max = 4
    Su_n = B_r * S_max
    bag_scans = torch.arange(Su_n, dtype=torch.long).view(B_r, S_max)
    bag_s_valid = torch.ones((B_r, S_max), dtype=torch.bool)

    # 35% full-bag 0%-CE, 15% partial-scan (50% per scan), 50% native CE preserved -> exact 42.5% expected
    drop_u = _sample_ce_drop_mask(
        Su_n,
        bag_scans,
        bag_s_valid,
        B_r,
        ce_drop_p=0.15,
        bag_ce_drop_p=0.35,
        device=torch.device("cpu"),
    )
    emp_scan_rate = float(drop_u.float().mean().item())
    assert 0.35 <= emp_scan_rate <= 0.50, f"Empirical CE-drop rate {emp_scan_rate:.4f} outside [0.35, 0.50]"

    drop_bs = drop_u.view(B_r, S_max)
    all_dropped_frac = float(drop_bs.all(dim=1).float().mean().item())
    none_dropped_frac = float((~drop_bs.any(dim=1)).float().mean().item())
    assert 0.31 <= all_dropped_frac <= 0.42
    assert 0.46 <= none_dropped_frac <= 0.56


def test_score_no_duel_subtracts_exact_beta_duel() -> None:
    import math

    import polars as pl

    from casmi.specuni.config import SpecUniConfig
    from casmi.specuni.model import SpecUni
    from scripts.specworld.score_equal_stagea_physics import _compute_score_no_duel

    cfg = SpecUniConfig(d_cross=32, cross_layers=1, duel_axial_layers=1, d_duel=32, free_score_scales=True)
    model = SpecUni(cfg).eval()
    target_bd = 0.991578
    with torch.no_grad():
        assert model.beta_duel_raw is not None
        model.beta_duel_raw.fill_(math.log(math.expm1(target_bd)))

    ll = torch.tensor([[3.5, -1.2, 0.7]])
    ion = torch.tensor([[0.4, 0.1, -0.2]])
    rc = torch.tensor([[1.8, -0.9, 0.3]])
    sd = torch.tensor([[2.5, -1.7, 0.9]])
    cv = torch.tensor([[True, True, True]])

    sc_full = model.combine_scores(ll, ion, rc, sd, cv)
    sc_no_duel = model.combine_scores(ll, ion, rc, torch.zeros_like(sd), cv)
    df = pl.DataFrame(
        {
            "specuni_score": sc_full[0].detach().tolist(),
            "specuni_s_duel": sd[0].detach().tolist(),
        }
    )
    recovered = _compute_score_no_duel(df, beta_duel=float(model.beta_duel.item())).to_numpy()
    expected = sc_no_duel[0].detach().numpy()
    assert np.allclose(recovered, expected, atol=1e-6), f"mismatch: {recovered} vs {expected}"

    # Verify legacy beta_duel=1.0 would have left a ~0.008422 * s_duel error
    wrong = _compute_score_no_duel(df, beta_duel=1.0).to_numpy()
    assert float(np.max(np.abs(wrong - expected))) > 0.015


def test_expand_h2_alias_closure_fixed_point() -> None:
    from casmi.specuni.expanded_data import expand_h2_alias_closure

    keys = ["K_A", "K_C", "K_D", "K_E"]
    aliases = [["K_B"], ["K_B"], ["K_C"], ["K_F"]]
    mask = np.array([True, False, False, False], dtype=np.bool_)

    closure, n_iters = expand_h2_alias_closure(keys, aliases, mask)
    assert closure == frozenset({"K_A", "K_B", "K_C", "K_D"})
    assert "K_E" not in closure and "K_F" not in closure
    assert n_iters >= 2


def test_v15_clean_serve_intact_top32_duel_uses_beta_duel(tmp_path: Path) -> None:
    import math

    import polars as pl

    from casmi.specuni.config import SpecUniConfig
    from casmi.specuni.model import SpecUni
    from casmi.v15_clean.serve import _apply_intact_top32_duel

    cfg = SpecUniConfig(d_cross=32, cross_layers=1, duel_axial_layers=1, d_duel=32, free_score_scales=True)
    model = SpecUni(cfg).eval()
    target_bd = 0.991578
    with torch.no_grad():
        assert model.beta_duel_raw is not None
        model.beta_duel_raw.fill_(math.log(math.expm1(target_bd)))

    ll = torch.tensor([[3.5, -1.2, 0.7]])
    ion = torch.tensor([[0.4, 0.1, -0.2]])
    rc = torch.tensor([[1.8, -0.9, 0.3]])
    sd = torch.tensor([[2.5, -1.7, 0.9]])
    cv = torch.tensor([[True, True, True]])

    sc_full = model.combine_scores(ll, ion, rc, sd, cv)[0].detach().tolist()
    sc_no_duel = model.combine_scores(ll, ion, rc, torch.zeros_like(sd), cv)[0].detach().numpy()
    ik14s = ["IK_A", "IK_B", "IK_C"]
    scored_df = pl.DataFrame(
        {
            "qid": [101, 101, 101],
            "ik14": ik14s,
            "specuni_score": sc_full,
            "specuni_s_duel": sd[0].detach().tolist(),
        }
    )
    cdf = pl.DataFrame({"qid": [101, 101, 101], "ik14": ik14s})
    qdf = pl.DataFrame({"qid": [101]})

    out = _apply_intact_top32_duel(
        model,
        scored_df,
        cdf,
        qdf,
        tmp_path,
        None,  # type: ignore[arg-type]
        torch.device("cpu"),
        heavy_qids=[101],
        dmode="ABC",
        top_k=0,
        overflow_stats={},
    ).sort("ik14")
    assert np.allclose(out["specuni_score"].to_numpy(), sc_no_duel, atol=1e-6)
    assert out["specuni_s_duel"].is_nan().all()




