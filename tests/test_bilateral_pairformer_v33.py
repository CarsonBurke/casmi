"""CPU-only unit tests (<2s each) for ``E-v33-full`` (``BilateralPairformerV33``, ``bilateral_packer``, ``train_e_v33``)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.optim import Muon
from casmi.v33 import (
    ATTRIB_DIM,
    DEFAULT_SKETCH_DIM,
    BilateralPackConfig,
    BilateralPairformerConfig,
    BilateralPairformerV33,
    ModelEMA,
    ScanPeaks,
    TemplateSpectrum,
    bilateral_listwise_loss,
    build_bilateral_peak_grid,
    build_v33_optimizers,
    collate_v33_bags,
    compute_lr_scale,
    partition_v33_parameters,
)

# Make scripts/v33/train_e_v33.py importable directly in tests.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from scripts.v33 import train_e_v33 as trainer  # noqa: E402


def _make_synthetic_bag(
    seed: int = 0,
    *,
    n_cands: int = 8,
    n_obs_per_scan: tuple[int, ...] = (6, 6),
    n_pred_bins: int = 10,
    n_templates: int = 3,
    pmz: float = 350.0,
    sketch_dim: int = 16,
    ctx_dim: int = 12,
    cand_phys_dim: int = 8,
    pack_cfg: BilateralPackConfig | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    scans: list[ScanPeaks] = []
    for s_idx, n_obs in enumerate(n_obs_per_scan):
        obs_mz = np.sort(rng.uniform(70.0, pmz - 20.0, size=n_obs))
        obs_int = rng.uniform(0.05, 1.0, size=n_obs).astype(np.float32)
        pred_mz = np.sort(rng.uniform(75.0, pmz - 15.0, size=n_pred_bins))
        # Ensure pred bins are distinct from obs_mz by > 0.2 Da
        for bi in range(n_pred_bins):
            while np.any(np.abs(obs_mz - pred_mz[bi]) < 0.25):
                pred_mz[bi] += 0.31
        pred_p = rng.uniform(0.0, 0.4, size=(n_cands, n_pred_bins)).astype(np.float32)
        # Make rival 0 have a sharp absent peak on bin 0 so disagreement is strong.
        pred_p[:, 0] = 0.0
        pred_p[0, 0] = 0.45

        scans.append(
            ScanPeaks(
                mz=obs_mz,
                intensity=obs_int,
                precursor_mz=pmz,
                obs_peak_ll=rng.uniform(-6.0, -0.2, size=(n_cands, n_obs)).astype(np.float32),
                obs_peak_explained=rng.uniform(0.0, 1.0, size=(n_cands, n_obs)).astype(np.float32),
                obs_peak_llr=rng.uniform(-3.0, 4.0, size=(n_cands, n_obs)).astype(np.float32),
                obs_peak_matched=rng.integers(0, 2, size=(n_cands, n_obs)).astype(np.float32),
                obs_p_pred=rng.uniform(0.0, 0.6, size=(n_cands, n_obs)).astype(np.float32),
                ce_norm=0.15 + 0.25 * s_idx,
                has_ce=True,
                adduct_id=1,
                instrument_id=s_idx % 3,
                obs_attrib=rng.uniform(0.0, 1.0, size=(n_cands, n_obs, ATTRIB_DIM)).astype(np.float32),
                obs_sketch=rng.normal(0.0, 0.5, size=(n_cands, n_obs, sketch_dim)).astype(np.float32),
                raw_mz=obs_mz,
                scan_id=s_idx,
                pred_bin_mz=pred_mz,
                pred_p_pred=pred_p,
                pred_attrib=rng.uniform(0.0, 1.0, size=(n_cands, n_pred_bins, ATTRIB_DIM)).astype(np.float32),
                pred_sketch=rng.normal(0.0, 0.5, size=(n_cands, n_pred_bins, sketch_dim)).astype(np.float32),
            )
        )

    templates = [
        TemplateSpectrum(
            mz=np.sort(rng.uniform(70.0, pmz - 10.0, size=8)),
            intensity=rng.uniform(0.1, 1.0, size=8).astype(np.float32),
            precursor_mz=pmz - 14.01565 * m,
            sim=float(0.85 - 0.1 * m),
            sketch=rng.normal(0.0, 0.5, size=(8, sketch_dim)).astype(np.float32),
        )
        for m in range(n_templates)
    ]

    formula_ids = np.array([0] * (n_cands // 2) + [1] * (n_cands - n_cands // 2), dtype=np.int64)
    ll_fwd = rng.uniform(-10.0, -1.0, size=(n_cands,)).astype(np.float32)
    cand_phys_feat = rng.normal(0.0, 1.0, size=(n_cands, cand_phys_dim)).astype(np.float32)
    ctx_feat = rng.normal(0.0, 1.0, size=(n_cands, ctx_dim)).astype(np.float32)
    ctx_feat[:, 0] = (rng.random(n_cands) < 0.3).astype(np.float32)  # is_c3
    is_gen = ctx_feat[:, 0] > 0.5

    pcfg = pack_cfg if pack_cfg is not None else BilateralPackConfig(
        max_obs_peaks=16,
        max_absent_peaks=12,
        max_templates=max(1, n_templates),
        max_tmpl_peaks=8,
        sketch_dim=sketch_dim,
    )
    return build_bilateral_peak_grid(
        scans,
        ll_fwd=ll_fwd,
        formula_ids=formula_ids,
        cand_phys_feat=cand_phys_feat,
        ctx_feat=ctx_feat,
        is_gen=is_gen,
        templates=templates,
        target=0,
        cfg=pcfg,
    )


def _activate_zero_init_branches(model: BilateralPairformerV33, scale: float = 0.05) -> None:
    """Perturb zero-init residual gates/heads deterministically so tests exercise every branch."""
    gen = torch.Generator().manual_seed(12345)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if (
                name.endswith("head_out.weight")
                or name.endswith("ctx_fc2.weight")
                or name.endswith("res_gate")
                or name.endswith("ce_inst_film.fc2.weight")
                or name.endswith("dm_bias.fc2.weight")
                or name.endswith("tmpl_match_bias.fc2.weight")
                or name.endswith("same_formula_bias")
            ):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)


# ---------------------------------------------------------------------------
# 1. Bilateral Packer Tests (Red-Team Upgrades #1, #2, #3)
# ---------------------------------------------------------------------------


def test_packer_disagreement_ranking_beats_majority_shared_bin() -> None:
    """Upgrade #1: Single-rival smoking-gun absent bin MUST beat majority-shared absent bin."""
    C = 20
    obs_mz = np.array([100.0, 140.0], dtype=np.float64)
    obs_int = np.array([1.0, 0.5], dtype=np.float32)

    # Bin 0 (150.0): majority-shared by all 20 candidates (p_pred=0.50 -> raw max/sum HUGE, disagreement = 0!)
    # Bin 1 (180.0): 18 candidates predict 0.50, 2 predict 0.45 (tiny disagreement)
    # Bin 2 (210.0): single-rival smoking gun (1 rival predicts 0.35, 19 predict 0.0 -> max - median = 0.35!)
    pred_bin_mz = np.array([150.0, 180.0, 210.0], dtype=np.float64)
    pred_p = np.zeros((C, 3), dtype=np.float32)
    pred_p[:, 0] = 0.50
    pred_p[:18, 1] = 0.50
    pred_p[18:, 1] = 0.45
    pred_p[7, 2] = 0.35

    sc = ScanPeaks(
        mz=obs_mz,
        intensity=obs_int,
        precursor_mz=300.0,
        obs_peak_ll=np.zeros((C, 2), dtype=np.float32),
        obs_peak_explained=np.ones((C, 2), dtype=np.float32),
        obs_peak_llr=np.zeros((C, 2), dtype=np.float32),
        obs_peak_matched=np.ones((C, 2), dtype=np.float32),
        obs_p_pred=np.full((C, 2), 0.3, dtype=np.float32),
        pred_bin_mz=pred_bin_mz,
        pred_p_pred=pred_p,
    )
    cfg = BilateralPackConfig(max_obs_peaks=8, max_absent_peaks=1, sketch_dim=8)
    bag = build_bilateral_peak_grid(
        [sc], ll_fwd=np.zeros(C, dtype=np.float32), formula_ids=np.zeros(C, dtype=np.int64), cfg=cfg
    )
    abs_mz = bag["peak_mz"][bag["peak_is_absent"]]
    assert abs_mz.shape == (1,)
    assert abs(float(abs_mz[0]) - 210.0) < 0.02, f"Expected smoking-gun bin 210.0, got {abs_mz}"

    # Verify identical selection using ragged per-candidate predicted inputs!
    rag_mz = [pred_bin_mz[pred_p[c] > 0.0] for c in range(C)]
    rag_p = [pred_p[c][pred_p[c] > 0.0] for c in range(C)]
    sc_rag = ScanPeaks(
        mz=obs_mz,
        intensity=obs_int,
        precursor_mz=300.0,
        obs_peak_ll=np.zeros((C, 2), dtype=np.float32),
        obs_peak_explained=np.ones((C, 2), dtype=np.float32),
        obs_peak_llr=np.zeros((C, 2), dtype=np.float32),
        obs_peak_matched=np.ones((C, 2), dtype=np.float32),
        obs_p_pred=np.full((C, 2), 0.3, dtype=np.float32),
        pred_ragged_mz=rag_mz,
        pred_ragged_p=rag_p,
    )
    bag_rag = build_bilateral_peak_grid(
        [sc_rag], ll_fwd=np.zeros(C, dtype=np.float32), formula_ids=np.zeros(C, dtype=np.int64), cfg=cfg
    )
    abs_mz_rag = bag_rag["peak_mz"][bag_rag["peak_is_absent"]]
    assert abs(float(abs_mz_rag[0]) - 210.0) < 0.02


def test_packer_physical_absence_window_raw_suppressed_and_per_scan_ce() -> None:
    """Upgrade #2 + learned PeakDetectionHead channels: soft boundary default & optional hard window clip."""
    C = 4
    pmz = 300.0
    # Scan 0 (10 eV): raw peaks at 80.0 (obs), 120.0 (raw pre-denoising above noise floor),
    #                 160.0 (below noise floor), suppressed_mz at 140.0.
    # Predicted bins:
    #   45.0  -> low-m/z soft boundary (kept with negative scan_min_obs_margin in soft mode; excluded in hard_window_clip)
    #   120.0 -> present in raw_mz above noise_floor -> ALWAYS EXCLUDED
    #   140.0 -> in suppressed_mz -> tagged with was_denoised_suppressed=1.0 in soft mode; excluded if exclude_suppressed_from_absent
    #   160.0 -> in raw_mz ONLY below noise_floor -> VALID ABSENT!
    #   180.0 -> truly absent at 10 eV, PRESENT at 40 eV -> absent ONLY on Scan 0!
    #   301.0 -> physically impossible > pmz + 0.5 -> ALWAYS EXCLUDED!
    pred_mz = np.array([45.0, 120.0, 140.0, 160.0, 180.0, 301.0], dtype=np.float64)
    pred_p = np.zeros((C, 6), dtype=np.float32)
    pred_p[0, :] = 0.40  # Candidate 0 strongly predicts all 6 bins

    sc0 = ScanPeaks(
        mz=np.array([80.0], dtype=np.float64),
        intensity=np.array([1.0], dtype=np.float32),
        precursor_mz=pmz,
        obs_peak_ll=np.zeros((C, 1), dtype=np.float32),
        obs_peak_explained=np.ones((C, 1), dtype=np.float32),
        obs_peak_llr=np.zeros((C, 1), dtype=np.float32),
        obs_peak_matched=np.ones((C, 1), dtype=np.float32),
        obs_p_pred=np.full((C, 1), 0.5, dtype=np.float32),
        ce_norm=0.10,
        has_ce=True,
        scan_id=10,
        raw_mz=np.array([80.0, 120.0, 160.0], dtype=np.float64),
        raw_intensity=np.array([1.0, 0.05, 0.001], dtype=np.float32),
        noise_floor=0.01,
        suppressed_mz=np.array([140.0], dtype=np.float64),
        pred_bin_mz=pred_mz,
        pred_p_pred=pred_p,
    )
    # Scan 1 (40 eV): 180.0 IS observed! 160.0 is absent.
    sc1 = ScanPeaks(
        mz=np.array([80.0, 180.0], dtype=np.float64),
        intensity=np.array([0.8, 1.0], dtype=np.float32),
        precursor_mz=pmz,
        obs_peak_ll=np.zeros((C, 2), dtype=np.float32),
        obs_peak_explained=np.ones((C, 2), dtype=np.float32),
        obs_peak_llr=np.zeros((C, 2), dtype=np.float32),
        obs_peak_matched=np.ones((C, 2), dtype=np.float32),
        obs_p_pred=np.full((C, 2), 0.5, dtype=np.float32),
        ce_norm=0.40,
        has_ce=True,
        scan_id=40,
        raw_mz=np.array([80.0, 180.0], dtype=np.float64),
        pred_bin_mz=np.array([160.0, 180.0], dtype=np.float64),
        pred_p_pred=pred_p[:, [3, 4]],
    )
    # 1. Default soft-boundary mode: passes was_denoised_suppressed & scan_min_obs_margin to PeakDetectionHead!
    bag_soft = build_bilateral_peak_grid(
        [sc0, sc1],
        ll_fwd=np.zeros(C, dtype=np.float32),
        cfg=BilateralPackConfig(max_obs_peaks=16, max_absent_peaks=16, sketch_dim=8),
    )
    abs_m_soft = bag_soft["peak_is_absent"]
    soft_mzs = [round(float(m), 1) for m in bag_soft["peak_mz"][abs_m_soft]]
    assert 120.0 not in soft_mzs  # Present in raw_mz above noise floor -> excluded!
    assert 301.0 not in soft_mzs  # Physically impossible > pmz + 0.5 -> excluded!
    assert 140.0 in soft_mzs      # Kept with was_denoised_suppressed=1.0 for PeakDetectionHead!
    idx_140 = np.flatnonzero(abs_m_soft & (np.abs(bag_soft["peak_mz"] - 140.0) < 0.05))[0]
    assert float(bag_soft["peak_feat"][idx_140, 14]) == 1.0  # was_denoised_suppressed == 1
    idx_45 = np.flatnonzero(abs_m_soft & (np.abs(bag_soft["peak_mz"] - 45.0) < 0.05))[0]
    assert float(bag_soft["peak_feat"][idx_45, 12]) < 0.0    # below scan_min_obs_mz!

    # 2. Hard-window + exclude-suppressed ablation mode:
    bag_hard = build_bilateral_peak_grid(
        [sc0, sc1],
        ll_fwd=np.zeros(C, dtype=np.float32),
        cfg=BilateralPackConfig(
            max_obs_peaks=16,
            max_absent_peaks=16,
            hard_window_clip=True,
            exclude_suppressed_from_absent=True,
            sketch_dim=8,
        ),
    )
    abs_mask = bag_hard["peak_is_absent"]
    abs_pairs = sorted(
        (int(sid), round(float(m), 1), round(float(ce), 2))
        for sid, m, ce in zip(
            bag_hard["peak_scan_id"][abs_mask], bag_hard["peak_mz"][abs_mask], bag_hard["peak_ce_norm"][abs_mask], strict=True
        )
    )
    assert abs_pairs == [(10, 160.0, 0.1), (10, 180.0, 0.1), (40, 160.0, 0.4)]


def test_packer_per_scan_quota_and_128_plus_64_capacity() -> None:
    """Upgrade #3: Water-filling per-scan quota balances multi-CE scans; 128+64=192 config works."""
    C = 4
    rng = np.random.default_rng(7)
    counts = (10, 40, 120)
    scans = []
    for s_idx, n_p in enumerate(counts):
        scans.append(
            ScanPeaks(
                mz=np.sort(rng.uniform(60.0, 340.0, size=n_p)),
                intensity=rng.uniform(0.01, 1.0, size=n_p).astype(np.float32),
                precursor_mz=360.0,
                obs_peak_ll=np.zeros((C, n_p), dtype=np.float32),
                obs_peak_explained=np.ones((C, n_p), dtype=np.float32),
                obs_peak_llr=np.zeros((C, n_p), dtype=np.float32),
                obs_peak_matched=np.ones((C, n_p), dtype=np.float32),
                obs_p_pred=np.full((C, n_p), 0.2, dtype=np.float32),
                ce_norm=0.1 * (s_idx + 1),
                has_ce=True,
                scan_id=s_idx + 1,
            )
        )
    bag64 = build_bilateral_peak_grid(
        scans,
        ll_fwd=np.zeros(C, dtype=np.float32),
        cfg=BilateralPackConfig(max_obs_peaks=64, max_absent_peaks=64, sketch_dim=8),
    )
    obs_sids = bag64["peak_scan_id"][~bag64["peak_is_absent"]]
    assert bag64["n_obs_peaks"] == 64
    assert int((obs_sids == 1).sum()) == 10
    assert int((obs_sids == 2).sum()) == 27
    assert int((obs_sids == 3).sum()) == 27

    # Also verify 128 + 64 = 192 configuration works cleanly in packer and model config.
    cfg192 = BilateralPairformerConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, max_obs_peaks=128, max_absent_peaks=64)
    assert cfg192.max_peaks == 192
    bag128 = build_bilateral_peak_grid(
        scans,
        ll_fwd=np.zeros(C, dtype=np.float32),
        cfg=BilateralPackConfig(max_obs_peaks=128, max_absent_peaks=64, sketch_dim=8),
    )
    assert bag128["n_obs_peaks"] == 128


def test_packer_precursor_peak_separation_and_ablation() -> None:
    """Surviving precursor peak (|mz - pmz| <= 1.5 Da) is separated into precursor_survival & excluded from P_obs."""
    C = 4
    pmz = 300.0
    # Huge surviving precursor at 300.0 (intensity 100.0) + 2 fragment peaks at 120.0 (2.0) and 180.0 (2.0).
    mz = np.array([120.0, 180.0, 300.0], dtype=np.float64)
    inten = np.array([2.0, 2.0, 96.0], dtype=np.float32)
    sc = ScanPeaks(
        mz=mz,
        intensity=inten,
        precursor_mz=pmz,
        obs_peak_ll=np.zeros((C, 3), dtype=np.float32),
        obs_peak_explained=np.ones((C, 3), dtype=np.float32),
        obs_peak_llr=np.zeros((C, 3), dtype=np.float32),
        obs_peak_matched=np.ones((C, 3), dtype=np.float32),
        obs_p_pred=np.full((C, 3), 0.3, dtype=np.float32),
    )

    bag_sep = build_bilateral_peak_grid(
        [sc],
        ll_fwd=np.zeros(C, dtype=np.float32),
        cfg=BilateralPackConfig(max_obs_peaks=8, max_absent_peaks=0, separate_precursor_peak=True, sketch_dim=8),
    )
    assert bag_sep["n_obs_peaks"] == 2
    np.testing.assert_allclose(bag_sep["peak_mz"], [120.0, 180.0], atol=1e-4)
    # Fragment weights renormalized cleanly over fragment peaks ONLY (0.5 / 0.5 instead of crushed by 96.0 precursor!)
    np.testing.assert_allclose(bag_sep["peak_w_safe"], [0.5, 0.5], atol=1e-5)
    assert bag_sep["precursor_survival"] == pytest.approx(0.96, abs=1e-4)
    np.testing.assert_allclose(bag_sep["peak_feat"][:, 10], [0.96, 0.96], atol=1e-4)

    # Ablatable via separate_precursor_peak=False: keeps precursor peak inside P_obs!
    bag_keep = build_bilateral_peak_grid(
        [sc],
        ll_fwd=np.zeros(C, dtype=np.float32),
        cfg=BilateralPackConfig(max_obs_peaks=8, max_absent_peaks=0, separate_precursor_peak=False, sketch_dim=8),
    )
    assert bag_keep["n_obs_peaks"] == 3
    np.testing.assert_allclose(bag_keep["peak_mz"], [120.0, 180.0, 300.0], atol=1e-4)
    assert float(bag_keep["peak_w_safe"][2]) > 0.90


# ---------------------------------------------------------------------------
# 2. Equivariance, Padding Invariance, Zero-Prior & Zero-Init Identity Tests
# ---------------------------------------------------------------------------


def test_exact_candidate_permutation_equivariance_packer_and_model() -> None:
    """Permuting candidate order produces identical absent bins and identical scores (< 1e-4)."""
    C = 10
    rng = np.random.default_rng(42)
    perm = rng.permutation(C)
    sketch_dim = 16
    ctx_dim = 12
    cand_phys_dim = 8

    obs_mz = np.sort(rng.uniform(70.0, 320.0, size=7))
    obs_int = rng.uniform(0.1, 1.0, size=7).astype(np.float32)
    # Use ragged predicted peaks so even binning order is tested for exact permutation invariance!
    base_bins = np.array([111.11, 135.42, 162.05, 198.77, 224.33, 255.89, 281.04], dtype=np.float64)
    raw_p = rng.uniform(0.0, 0.5, size=(C, len(base_bins))).astype(np.float32)
    raw_p[raw_p < 0.1] = 0.0
    raw_attr = rng.uniform(0.0, 1.0, size=(C, len(base_bins), ATTRIB_DIM)).astype(np.float32)
    raw_sk = rng.normal(0.0, 0.5, size=(C, len(base_bins), sketch_dim)).astype(np.float32)

    obs_ll = rng.uniform(-5.0, -0.2, size=(C, 7)).astype(np.float32)
    obs_exp = rng.uniform(0.0, 1.0, size=(C, 7)).astype(np.float32)
    obs_llr = rng.uniform(-2.0, 3.0, size=(C, 7)).astype(np.float32)
    obs_mat = rng.integers(0, 2, size=(C, 7)).astype(np.float32)
    obs_pp = rng.uniform(0.0, 0.5, size=(C, 7)).astype(np.float32)
    obs_attr = rng.uniform(0.0, 1.0, size=(C, 7, ATTRIB_DIM)).astype(np.float32)
    obs_sk = rng.normal(0.0, 0.5, size=(C, 7, sketch_dim)).astype(np.float32)
    ll_fwd = rng.uniform(-8.0, -1.0, size=(C,)).astype(np.float32)
    fids = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    cphys = rng.normal(0.0, 1.0, size=(C, cand_phys_dim)).astype(np.float32)
    ctx = rng.normal(0.0, 1.0, size=(C, ctx_dim)).astype(np.float32)
    ctx[:, 0] = (rng.random(C) < 0.3).astype(np.float32)

    tmpls = [
        TemplateSpectrum(
            mz=np.array([95.0, 150.0, 210.0]),
            intensity=np.array([0.5, 1.0, 0.3], dtype=np.float32),
            precursor_mz=336.0,
            sim=0.8,
            sketch=rng.normal(0.0, 0.5, size=(3, sketch_dim)).astype(np.float32),
        )
    ]

    def _build(order: np.ndarray) -> dict:
        rag_mz = [base_bins[raw_p[c] > 0.0] for c in order]
        rag_p = [raw_p[c][raw_p[c] > 0.0] for c in order]
        rag_a = [raw_attr[c][raw_p[c] > 0.0] for c in order]
        rag_s = [raw_sk[c][raw_p[c] > 0.0] for c in order]
        sc = ScanPeaks(
            mz=obs_mz,
            intensity=obs_int,
            precursor_mz=350.0,
            obs_peak_ll=obs_ll[order],
            obs_peak_explained=obs_exp[order],
            obs_peak_llr=obs_llr[order],
            obs_peak_matched=obs_mat[order],
            obs_p_pred=obs_pp[order],
            ce_norm=0.3,
            has_ce=True,
            obs_attrib=obs_attr[order],
            obs_sketch=obs_sk[order],
            raw_mz=obs_mz,
            pred_ragged_mz=rag_mz,
            pred_ragged_p=rag_p,
            pred_ragged_attrib=rag_a,
            pred_ragged_sketch=rag_s,
        )
        return build_bilateral_peak_grid(
            [sc],
            ll_fwd=ll_fwd[order],
            formula_ids=fids[order],
            cand_phys_feat=cphys[order],
            ctx_feat=ctx[order],
            templates=tmpls,
            cfg=BilateralPackConfig(max_obs_peaks=16, max_absent_peaks=4, sketch_dim=sketch_dim),
        )

    bag_a = _build(np.arange(C))
    bag_b = _build(perm)

    # Exact bit-identical bilateral peak grid columns!
    np.testing.assert_array_equal(bag_a["peak_mz"], bag_b["peak_mz"])
    np.testing.assert_array_equal(bag_a["peak_is_absent"], bag_b["peak_is_absent"])
    np.testing.assert_allclose(bag_a["p_pred"][perm], bag_b["p_pred"], atol=1e-6)

    # Exact candidate-permutation equivariance through the full model (Stream A + Stream B + Templates)!
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
        context_mode="dual_stream",
    )
    model = BilateralPairformerV33(cfg).eval()
    _activate_zero_init_branches(model, scale=0.08)

    ba = collate_v33_bags([bag_a], sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    bb = collate_v33_bags([bag_b], sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    with torch.no_grad():
        oa = model(**{k: v for k, v in ba.items() if k not in ("target", "bag_pmz")})
        ob = model(**{k: v for k, v in bb.items() if k not in ("target", "bag_pmz")})

    perm_t = torch.from_numpy(perm).long()
    for key in ("ll_total", "ll_phys", "delta_phys", "delta_ctx"):
        diff = (oa[key][0, perm_t] - ob[key][0]).abs().max().item()
        assert diff < 1e-4, f"Permutation equivariance failed on {key}: max_abs_diff={diff}"
    unexp_diff = (oa["bag_unexp_summary"] - ob["bag_unexp_summary"]).abs().max().item()
    assert unexp_diff < 1e-6


def test_padding_invariance_candidates_peaks_and_templates() -> None:
    """Padding extra invalid candidates, peaks, or templates changes valid outputs by < 1e-5."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    bag = _make_synthetic_bag(seed=11, n_cands=6, sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
    )
    model = BilateralPairformerV33(cfg).eval()
    _activate_zero_init_branches(model, scale=0.08)

    b_tight = collate_v33_bags([bag], sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    b_pad = collate_v33_bags(
        [bag],
        pad_c=14,
        pad_p=int(bag["peak_ll"].shape[1]) + 10,
        max_peaks=64,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
    )
    # Also pad extra invalid template slots!
    B, M, Pt, D_tf = b_pad["tmpl_peak_feat"].shape
    b_pad["tmpl_peak_feat"] = torch.cat([b_pad["tmpl_peak_feat"], torch.randn(B, 2, Pt, D_tf)], dim=1)
    b_pad["tmpl_sketch"] = torch.cat([b_pad["tmpl_sketch"], torch.randn(B, 2, Pt, sketch_dim)], dim=1)
    b_pad["tmpl_mz"] = torch.cat([b_pad["tmpl_mz"], torch.full((B, 2, Pt), 150.0)], dim=1)
    b_pad["tmpl_dpmz"] = torch.cat([b_pad["tmpl_dpmz"], torch.zeros(B, 2)], dim=1)
    if "tmpl_pmz" in b_pad:
        b_pad["tmpl_pmz"] = torch.cat([b_pad["tmpl_pmz"], torch.zeros(B, 2)], dim=1)
    b_pad["tmpl_valid"] = torch.cat([b_pad["tmpl_valid"], torch.zeros(B, 2, Pt, dtype=torch.bool)], dim=1)
    # Poison padded candidate & peak cells with extreme values to verify strict masking!
    b_pad["peak_ll"][:, 6:, :] = 999.0
    b_pad["p_pred"][:, :, int(bag["peak_ll"].shape[1]) :] = 1.0

    with torch.no_grad():
        o_tight = model(**{k: v for k, v in b_tight.items() if k not in ("target", "bag_pmz")})
        o_pad = model(**{k: v for k, v in b_pad.items() if k not in ("target", "bag_pmz")})

    for key in ("ll_total", "ll_phys", "delta_phys", "delta_ctx"):
        diff = (o_tight[key][:, :6] - o_pad[key][:, :6]).abs().max().item()
        assert diff < 1e-5, f"Padding invariance violated on {key}: max_abs_diff={diff}"
        assert o_pad[key][:, 6:].abs().max().item() == 0.0


def test_rule5_stream_a_zero_prior_isolation_c3_np_likeness_and_unexp_summary() -> None:
    """Stream A MUST have EXACT 0.0 sensitivity to ctx_feat; C3 np_likeness MUST be strictly 0."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    bag = _make_synthetic_bag(seed=21, n_cands=8, sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
        is_c3_col_idx=0,
        np_likeness_col_idx=1,
        prior_clear_col_indices=(2, 3, 4, 5),
        context_mode="dual_stream",
    )
    model = BilateralPairformerV33(cfg).eval()
    _activate_zero_init_branches(model, scale=0.1)

    b1 = collate_v33_bags([bag], sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["ctx_feat"] = torch.randn_like(b1["ctx_feat"]) * 10.0

    with torch.no_grad():
        o1 = model(**{k: v for k, v in b1.items() if k not in ("target", "bag_pmz")})
        o2 = model(**{k: v for k, v in b2.items() if k not in ("target", "bag_pmz")})

    # EXACT 0.0 difference on Stream A ll_phys & delta_phys!
    assert (o1["ll_phys"] - o2["ll_phys"]).abs().max().item() == 0.0
    assert (o1["delta_phys"] - o2["delta_phys"]).abs().max().item() == 0.0
    # Stream B DOES change when ctx_feat changes.
    assert (o1["delta_ctx"] - o2["delta_ctx"]).abs().max().item() > 1e-4

    # Strict Rule-5: np_likeness == 0 on is_c3 == 1!
    b_c3 = {k: v.clone() for k, v in b1.items()}
    b_c3["ctx_feat"][0, :, 0] = 1.0  # all candidates are is_c3 == 1
    b_c3_mod = {k: v.clone() for k, v in b_c3.items()}
    b_c3_mod["ctx_feat"][0, :, 1] = 9.5  # mutate np_likeness on is_c3 == 1
    with torch.no_grad():
        oc1 = model(**{k: v for k, v in b_c3.items() if k not in ("target", "bag_pmz")})
        oc2 = model(**{k: v for k, v in b_c3_mod.items() if k not in ("target", "bag_pmz")})
    assert (oc1["delta_ctx"] - oc2["delta_ctx"]).abs().max().item() == 0.0

    # Cleared-prior evaluation: mutating prior_clear_col_indices changes cleared output by EXACT 0.0!
    b_p1 = {k: v.clone() for k, v in b1.items()}
    b_p2 = {k: v.clone() for k, v in b1.items()}
    b_p2["ctx_feat"][0, :, [2, 3, 4, 5]] = 15.0
    with torch.no_grad():
        op1 = model(**{k: v for k, v in b_p1.items() if k not in ("target", "bag_pmz")}, clear_priors=True)
        op2 = model(**{k: v for k, v in b_p2.items() if k not in ("target", "bag_pmz")}, clear_priors=True)
    assert (op1["delta_ctx"] - op2["delta_ctx"]).abs().max().item() == 0.0

    # Upgrade #4: Unexplained-observed-peak bag summary reflects slate coverage accurately!
    b_unexp = {k: v.clone() for k, v in b1.items()}
    b_unexp["peak_explained"].zero_()
    b_unexp["peak_matched"].zero_()
    with torch.no_grad():
        ou = model(**{k: v for k, v in b_unexp.items() if k not in ("target", "bag_pmz")})
    assert torch.allclose(ou["bag_unexp_summary"], torch.ones_like(ou["bag_unexp_summary"]), atol=1e-5)


def test_zero_init_template_identity_and_missing_templates() -> None:
    """Untrained template branch adds exact 0.0; M=0 / all-False / None templates are finite & identical."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    bag = _make_synthetic_bag(seed=33, n_cands=6, n_templates=4, sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
        use_template_track=True,
    )
    model = BilateralPairformerV33(cfg).eval()
    batch = collate_v33_bags([bag], sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)

    # First: at exact init, delta_phys == 0 and delta_ctx == 0.
    with torch.no_grad():
        o_init = model(**{k: v for k, v in batch.items() if k not in ("target", "bag_pmz")})
    assert o_init["delta_phys"].abs().max().item() == 0.0
    assert o_init["delta_ctx"].abs().max().item() == 0.0

    # Now activate head_out ONLY (keep tmpl_attn.res_gate at exact 0.0!) -> template branch MUST add exact 0.0!
    with torch.no_grad():
        torch.nn.init.normal_(model.head_out.weight, std=0.05)

    kw_base = {k: v for k, v in batch.items() if k not in ("target", "bag_pmz")}
    kw_none = {k: v for k, v in kw_base.items() if not k.startswith("tmpl_")}
    kw_m0 = dict(kw_base)
    kw_m0["tmpl_peak_feat"] = batch["tmpl_peak_feat"][:, :0]
    kw_m0["tmpl_sketch"] = batch["tmpl_sketch"][:, :0]
    kw_m0["tmpl_mz"] = batch["tmpl_mz"][:, :0]
    kw_m0["tmpl_dpmz"] = batch["tmpl_dpmz"][:, :0]
    kw_m0["tmpl_valid"] = batch["tmpl_valid"][:, :0]
    kw_false = dict(kw_base)
    kw_false["tmpl_valid"] = torch.zeros_like(batch["tmpl_valid"])

    with torch.no_grad():
        o_with = model(**kw_base)
        o_none = model(**kw_none)
        o_m0 = model(**kw_m0)
        o_false = model(**kw_false)

    assert o_with["delta_phys"].abs().max().item() > 1e-4
    for name, other in (("none", o_none), ("m0", o_m0), ("all_false", o_false)):
        assert torch.isfinite(other["ll_total"]).all(), f"Non-finite output for {name}"
        assert (o_with["ll_phys"] - other["ll_phys"]).abs().max().item() == 0.0, f"Template identity failed for {name}"


# ---------------------------------------------------------------------------
# 3. Gradient Flow Across All Branches & Context Modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("context_mode", ("dual_stream", "context_in_trunk", "posthoc_pi_only"))
def test_gradient_flow_every_branch_and_mode(context_mode: str) -> None:
    """Verify non-zero finite gradients flow through EVERY trainable branch in all 3 context modes."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    bags = [
        _make_synthetic_bag(seed=100 + i, n_cands=6, sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
        for i in range(2)
    ]
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
        context_mode=context_mode,
        prior_clear_prob=0.0,
        learn_fwd_scale=True,
    )
    model = BilateralPairformerV33(cfg).train()
    _activate_zero_init_branches(model, scale=0.05)

    batch = collate_v33_bags(bags, sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    out = model(**{k: v for k, v in batch.items() if k not in ("target", "bag_pmz")})
    loss, _ = bilateral_listwise_loss(
        out,
        cand_valid=batch["cand_valid"],
        same_formula=batch["same_formula"],
        target=batch["target"],
        sf_ce_weight=0.5,
        phys_aux_weight=1.0,
    )
    loss.backward()

    # Check key branch representatives all have finite, non-zero gradients!
    required_prefixes = [
        "peak_det_head.",
        "in_proj.",
        "ce_inst_film.",
        "dm_bias.",
        "tmpl_encoder.",
        "tmpl_match_bias.",
        "layers.0.peak_attn.",
        "layers.0.cand_attn.",
        "layers.0.same_formula_bias",
        "layers.0.tmpl_attn.",
        "layers.0.ffn.",
        "pool_gate.",
        "head_fc1.",
        "head_out.",
        "raw_w0",
    ]
    if context_mode == "dual_stream":
        required_prefixes.append("stream_b.")
    elif context_mode == "context_in_trunk":
        required_prefixes.append("ctx_trunk_proj.")

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name} in mode={context_mode}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name} in mode={context_mode}"

    for pref in required_prefixes:
        branch_grads = [p.grad.abs().max().item() for n, p in model.named_parameters() if n.startswith(pref)]
        assert branch_grads and max(branch_grads) > 0.0, f"Zero grad on branch {pref} in mode={context_mode}"

    # Verify set_stream_b_only + oof_ll_phys fast path in dual_stream mode!
    if context_mode == "dual_stream":
        model.zero_grad()
        model.set_stream_b_only(True)
        oof_ll = torch.randn_like(batch["ll_fwd"])
        out_oof = model(**{k: v for k, v in batch.items() if k not in ("target", "bag_pmz")}, oof_ll_phys=oof_ll)
        loss_oof, _ = bilateral_listwise_loss(
            out_oof,
            cand_valid=batch["cand_valid"],
            same_formula=batch["same_formula"],
            target=batch["target"],
            stream_b_only=True,
        )
        loss_oof.backward()
        for n, p in model.named_parameters():
            if n.startswith("stream_b."):
                assert p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
            else:
                assert not p.requires_grad and p.grad is None


def test_ablation_toggles_no_templates_no_absent_no_cand_axis() -> None:
    """Verify clean forward+backward with --no-templates, --no-absent-peaks, --no-candidate-axis."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    bag = _make_synthetic_bag(seed=55, n_cands=6, sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        use_absent_peaks=False,
        use_template_track=False,
        use_candidate_axis=False,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
    )
    model = BilateralPairformerV33(cfg).train()
    _activate_zero_init_branches(model, scale=0.05)
    batch = collate_v33_bags([bag], drop_absent_peaks=True, sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    out = model(**{k: v for k, v in batch.items() if k not in ("target", "bag_pmz")})
    loss, _ = bilateral_listwise_loss(out, batch["cand_valid"], batch["same_formula"], batch["target"])
    loss.backward()
    assert torch.isfinite(loss)
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {n}"


# ---------------------------------------------------------------------------
# 4. NorMuon/AdamW Partition, EMA, WSD Schedule, and Trainer Smoke Test
# ---------------------------------------------------------------------------


def test_normuon_adamw_param_partition_ema_and_schedule() -> None:
    """Verify exact NorMuon/AdamW param partition (0 WD on norms/biases/embeddings), EMA, and WSD."""
    cfg = BilateralPairformerConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, sketch_dim=16, cand_phys_dim=8, ctx_dim=12)
    model = BilateralPairformerV33(cfg)

    parts_nm = partition_v33_parameters(model, use_normuon=True)
    all_grouped = [p for ps in parts_nm.values() for p in ps]
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(all_grouped) == len(all_trainable)
    assert len({id(p) for p in all_grouped}) == len(all_trainable)
    assert len(parts_nm["muon_qkv"]) > 0
    assert len(parts_nm["muon_swiglu"]) > 0
    assert len(parts_nm["muon_trunk"]) > 0
    assert len(parts_nm["muon_tmpl"]) > 0
    assert len(parts_nm["adam_no_decay"]) > 0

    opt_nm = build_v33_optimizers(model, optim="normuon", compile_muon=False)
    assert isinstance(opt_nm.optimizers[0], Muon)
    assert isinstance(opt_nm.optimizers[1], torch.optim.AdamW)
    # Verify AdamW no-decay group has exact weight_decay == 0.0
    assert opt_nm.optimizers[1].param_groups[-1]["weight_decay"] == 0.0

    opt_aw = build_v33_optimizers(model, optim="adamw")
    assert len(opt_aw.optimizers) == 1
    assert isinstance(opt_aw.optimizers[0], torch.optim.AdamW)

    # Schedule checks (WSD & cosine).
    assert compute_lr_scale(0, 100, warmup_steps=10, schedule="wsd") == pytest.approx(0.1)
    assert compute_lr_scale(50, 100, warmup_steps=10, schedule="wsd", stable_frac=0.7) == pytest.approx(1.0)
    assert compute_lr_scale(99, 100, warmup_steps=10, schedule="wsd", stable_frac=0.7, min_lr_ratio=0.05) < 0.2
    assert compute_lr_scale(55, 100, warmup_steps=10, schedule="cosine", min_lr_ratio=0.05) < 0.6

    # EMA update & context swap restore check.
    ema = ModelEMA(model, decay=0.9)
    w_orig = model.head_fc1.weight.detach().clone()
    with torch.no_grad():
        model.head_fc1.weight.add_(1.0)
    w_shifted = model.head_fc1.weight.detach().clone()
    ema.update(model)
    with ema.average_parameters(model):
        w_ema = model.head_fc1.weight.detach().clone()
        assert (w_ema - w_orig).abs().max().item() > 0.05
        assert (w_ema - w_shifted).abs().max().item() > 0.05
    # After exiting context manager, weights are cleanly restored to w_shifted!
    assert torch.equal(model.head_fc1.weight.detach(), w_shifted)


def test_trainer_one_step_and_full_cli_with_validation_gates(tmp_path: Path) -> None:
    """Synthetic 1-step NorMuon training loop + validation gates (swap, tmpl, absent-perm, cleared-prior)."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    train_bags = [
        _make_synthetic_bag(seed=200 + i, n_cands=6, pmz=350.0 + 0.5 * (i % 2), sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
        for i in range(6)
    ]
    val_bags = [
        _make_synthetic_bag(seed=300 + i, n_cands=6, pmz=350.0 + 0.5 * (i % 2), sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
        for i in range(6)
    ]

    shard_dir = tmp_path / "train_shards"
    shard_dir.mkdir()
    torch.save({"bags": train_bags[:3]}, shard_dir / "part-000.pt")
    torch.save({"bags": train_bags[3:]}, shard_dir / "part-001.pt")
    val_path = tmp_path / "val.pt"
    torch.save({"bags": val_bags}, val_path)
    out_dir = tmp_path / "run_out"

    summary = trainer.main(
        [
            "--train-packs",
            str(shard_dir),
            "--val-pack",
            str(val_path),
            "--out-dir",
            str(out_dir),
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--d-ff",
            "64",
            "--max-obs-peaks",
            "16",
            "--max-absent-peaks",
            "12",
            "--sketch-dim",
            str(sketch_dim),
            "--cand-phys-dim",
            str(cand_phys_dim),
            "--ctx-dim",
            str(ctx_dim),
            "--optim",
            "normuon",
            "--schedule",
            "wsd",
            "--warmup-steps",
            "1",
            "--ema-decay",
            "0.99",
            "--epochs",
            "1",
            "--batch-size",
            "3",
            "--val-batch-size",
            "3",
            "--device",
            "cpu",
            "--no-bf16",
            "--log-every",
            "0",
            "--seed",
            "2026",
        ]
    )

    assert summary["final_step"] >= 2
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "summary.json").exists()
    val_rep = summary["history"][0]["val"]
    assert "full_total" in val_rep["eval"]
    assert "cleared_prior_total" in val_rep["eval"]
    assert "stream_a_phys" in val_rep["eval"]
    assert "same_precursor_swap_gate" in val_rep
    assert "permuted_template_control" in val_rep
    assert "absent_bin_permutation_control" in val_rep
    assert val_rep["absent_bin_permutation_control"]["n_bags_with_absent"] == 6


# ---------------------------------------------------------------------------
# 5. Red-Team Regression Tests (P0/P1/P2 Fixes)
# ---------------------------------------------------------------------------


def test_dual_stream_exact_zero_ctx_gradient_leak_into_stream_a() -> None:
    """P0 #2: In dual_stream joint training, mutating ctx_feat MUST change Stream A gradients by EXACT 0.0."""
    sketch_dim, ctx_dim, cand_phys_dim = 16, 12, 8
    bags = [
        _make_synthetic_bag(seed=400 + i, n_cands=6, sketch_dim=sketch_dim, ctx_dim=ctx_dim, cand_phys_dim=cand_phys_dim)
        for i in range(2)
    ]
    cfg = BilateralPairformerConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        sketch_dim=sketch_dim,
        cand_phys_dim=cand_phys_dim,
        ctx_dim=ctx_dim,
        context_mode="dual_stream",
        prior_clear_prob=0.0,
    )
    model = BilateralPairformerV33(cfg).train()
    _activate_zero_init_branches(model, scale=0.08)

    b1 = collate_v33_bags(bags, sketch_dim=sketch_dim, cand_phys_dim=cand_phys_dim, ctx_dim=ctx_dim)
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["ctx_feat"] = torch.randn_like(b1["ctx_feat"]) * 12.0

    def _run_grads(b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        out = model(**{k: v for k, v in b.items() if k not in ("target", "bag_pmz")})
        loss, _ = bilateral_listwise_loss(out, b["cand_valid"], b["same_formula"], b["target"])
        loss.backward()
        return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    g1 = _run_grads(b1)
    g2 = _run_grads(b2)
    for n in g1:
        if not n.startswith("stream_b."):
            diff = (g1[n] - g2[n]).abs().max().item()
            assert diff == 0.0, f"Rule-5 ctx gradient leak into Stream A param {n}: max_diff={diff}"
    # Stream B gradients MUST differ when ctx_feat changes!
    assert (g1["stream_b.ctx_fc2.weight"] - g2["stream_b.ctx_fc2.weight"]).abs().max().item() > 1e-4


def test_ema_unwraps_orig_mod_and_normuon_survives_sketch_toggle() -> None:
    """P0 #1 & P1 #7: ModelEMA updates cleanly through _orig_mod wrappers; NorMuon survives cand_sketch=None toggle."""
    cfg = BilateralPairformerConfig(
        d_model=32, n_layers=1, n_heads=4, d_ff=64, sketch_dim=32, cand_phys_dim=8, ctx_dim=12
    )
    model = BilateralPairformerV33(cfg).train()
    _activate_zero_init_branches(model, scale=0.05)
    ema = ModelEMA(model, decay=0.9)

    class _CompiledMock(torch.nn.Module):
        def __init__(self, orig: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = orig

    wrapped = _CompiledMock(model)
    w0 = ema.shadow["head_fc1.weight"].clone()
    with torch.no_grad():
        model.head_fc1.weight.add_(2.0)
    ema.update(wrapped)
    assert (ema.shadow["head_fc1.weight"] - w0).abs().max().item() > 0.1

    # NorMuon step with cand_sketch present -> then cand_sketch=None on step 2 (sketch_dim == d_model == 32!).
    opt = build_v33_optimizers(model, optim="normuon", compile_muon=False)
    bag = _make_synthetic_bag(seed=501, n_cands=5, sketch_dim=32, ctx_dim=12, cand_phys_dim=8)
    b = collate_v33_bags([bag], sketch_dim=32, cand_phys_dim=8, ctx_dim=12)

    for drop_sketch in (False, True):
        opt.zero_grad()
        kw = {k: v for k, v in b.items() if k not in ("target", "bag_pmz")}
        if drop_sketch:
            kw["cand_sketch"] = None
        out = model(**kw)
        loss, _ = bilateral_listwise_loss(out, b["cand_valid"], b["same_formula"], b["target"])
        loss.backward()
        opt.step()


def test_collate_mixed_templates_separate_obs_abs_caps_no_gen_negatives_and_sort() -> None:
    """P0 #5, P1 #8, P2 #11: Mixed M=0/M=3 templates, separate obs/abs caps, C3 --no-gen-negatives, template sorting."""
    from casmi.v33 import compute_v33_same_precursor_swap_gate, pack_templates

    # 1. pack_templates sorts descending by sim!
    t_lo = TemplateSpectrum(mz=np.array([100.0]), intensity=np.array([1.0], dtype=np.float32), precursor_mz=300.0, sim=0.2)
    t_hi = TemplateSpectrum(mz=np.array([200.0]), intensity=np.array([1.0], dtype=np.float32), precursor_mz=300.0, sim=0.95)
    tp = pack_templates([t_lo, t_hi], query_pmz=300.0, query_obs_mz=np.array([100.0, 200.0]), max_templates=1, max_tmpl_peaks=4, sketch_dim=8)
    assert float(tp["tmpl_mz"][0, 0]) == pytest.approx(200.0)
    assert float(tp["tmpl_peak_feat"][0, 0, 4]) == pytest.approx(0.95)

    # 2. Mixed M=0 (bag 0) and M=3 (bag 1) templates MUST preserve M_max=3!
    b0 = _make_synthetic_bag(seed=601, n_cands=6, n_templates=0, sketch_dim=16, ctx_dim=12, cand_phys_dim=8)
    b0["tmpl_peak_feat"] = b0["tmpl_peak_feat"][:0]
    b0["tmpl_sketch"] = b0["tmpl_sketch"][:0]
    b0["tmpl_mz"] = b0["tmpl_mz"][:0]
    b0["tmpl_dpmz"] = b0["tmpl_dpmz"][:0]
    b0["tmpl_valid"] = b0["tmpl_valid"][:0]
    b1 = _make_synthetic_bag(seed=602, n_cands=6, n_templates=3, sketch_dim=16, ctx_dim=12, cand_phys_dim=8)
    # Mark bag 1 target as generated (C3) to verify --no-gen-negatives strips C3 target too (no shortcut!).
    b1["is_gen"][0] = True
    b1["target"] = 0

    col = collate_v33_bags(
        [b0, b1],
        max_peaks=8,
        max_obs_peaks=4,
        max_absent_peaks=4,
        drop_gen_negatives=True,
        sketch_dim=16,
        cand_phys_dim=8,
        ctx_dim=12,
    )
    assert col["tmpl_peak_feat"].shape[1] == 3
    assert bool(col["tmpl_valid"][1].any())
    # Separate obs & absent caps preserve BOTH obs and absent peaks instead of slicing away all absent peaks!
    assert int((col["peak_valid"][0] & (~col["peak_is_absent"][0])).sum()) == 4
    assert int((col["peak_valid"][0] & col["peak_is_absent"][0]).sum()) == 4
    # C3 bag target masked out cleanly under drop_gen_negatives=True (zero is_c3==1 shortcut!).
    assert int(col["target"][1].item()) == -1
    assert not bool(col["cand_valid"][1, 0].item())

    # 3. Swap gate fails closed when n_matched == 0 (single bag B=1)!
    cfg = BilateralPairformerConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, sketch_dim=16, cand_phys_dim=8, ctx_dim=12)
    m = BilateralPairformerV33(cfg).eval()
    b_single = collate_v33_bags([b1], sketch_dim=16, cand_phys_dim=8, ctx_dim=12)
    gate = compute_v33_same_precursor_swap_gate(m, b_single)
    assert gate["n_matched_bags"] == 0
    assert gate["passed"] is False


def test_fix3_occupancy_head_no_p_pred_cap_and_truth_only_bce() -> None:
    """Fix 3 (§2.2): 2%-intensity ion achieves p_occ >= 0.90 & absence penalty <= -2.3 nats; BCE is truth-only."""
    from casmi.v33.bilateral_packer import PEAK_STATIC_DIM
    from casmi.v33.bilateral_pairformer import PeakDetectionHead, compute_truth_occupancy_bce

    head = PeakDetectionHead(n_instruments=8, d_instrument=4, hidden=16)
    with torch.no_grad():
        head.fc2.weight.zero_()
        head.fc2.bias.fill_(2.5)  # sigmoid(2.5) ~= 0.924

    B, C, P = 1, 3, 4
    peak_feat = torch.zeros((B, P, PEAK_STATIC_DIM), dtype=torch.float32)
    peak_feat[0, :, 8] = 0.300  # pmz = 300 Da
    peak_feat[0, :, 12] = 0.1   # above scan_min_obs_mz
    peak_inst = torch.zeros((B, P), dtype=torch.long)
    p_pred = torch.full((B, C, P), 0.02, dtype=torch.float32)
    cp_mask = torch.ones((B, C, P), dtype=torch.bool)

    det_feat, occ_logits, p_occ, absent_log_1m_p = head.forward_with_logits(peak_feat, peak_inst, p_pred, cp_mask)
    assert float(p_occ.min().item()) >= 0.90, f"Expected p_occ >= 0.90 on p_pred=0.02, got {p_occ.min().item()}"
    assert float(absent_log_1m_p.max().item()) <= -2.3, (
        f"Absence penalty must NOT be capped at -0.0202 nats; got {absent_log_1m_p.max().item()}"
    )
    assert torch.allclose(det_feat[..., 0], p_occ)
    assert torch.allclose(det_feat[..., 1], absent_log_1m_p / 5.0)

    # Verify candidate-dependence: different p_pred values produce different occ_logits with non-zero fc weights.
    head2 = PeakDetectionHead(n_instruments=8, d_instrument=4, hidden=16)
    p_pred_diff = torch.tensor([[[0.01, 0.01, 0.01, 0.01], [0.80, 0.80, 0.80, 0.80], [0.02, 0.02, 0.02, 0.02]]])
    _, logits2, _, _ = head2.forward_with_logits(peak_feat, peak_inst, p_pred_diff, cp_mask)
    assert (logits2[0, 0] - logits2[0, 1]).abs().max().item() > 1e-4, "PeakDetectionHead must not be candidate-blind!"

    # Verify compute_truth_occupancy_bce supervises ONLY truth candidate and masks suppressed / out-of-window / padded bins!
    occ_req = torch.zeros((1, 3, 5), dtype=torch.float32, requires_grad=True)
    # Cols: 0=obs matched (y=1), 1=absent in-window (y=0), 2=absent suppressed (masked), 3=absent out-of-window (masked), 4=padded (masked)
    peak_mz = torch.tensor([[120.0, 150.0, 160.0, 305.0, 180.0]])
    pf5 = torch.zeros((1, 5, PEAK_STATIC_DIM), dtype=torch.float32)
    pf5[0, :, 8] = 0.300   # pmz = 300 Da
    pf5[0, :, 12] = 0.1
    pf5[0, 2, 14] = 1.0    # col 2 suppressed -> MUST be masked!
    peak_is_absent = torch.tensor([[False, True, True, True, True]])
    peak_valid = torch.tensor([[True, True, True, True, False]])  # col 4 padded -> MUST be masked!
    peak_matched = torch.ones((1, 3, 5), dtype=torch.float32)
    pp5 = torch.full((1, 3, 5), 0.1, dtype=torch.float32)
    cand_valid = torch.ones((1, 3), dtype=torch.bool)
    target = torch.tensor([1], dtype=torch.long)  # truth is cand 1; cands 0 & 2 are decoys!

    bce = compute_truth_occupancy_bce(
        occ_req, pp5, peak_matched, peak_mz, pf5, peak_is_absent, peak_valid, cand_valid, target
    )
    bce.backward()
    g = occ_req.grad
    assert g is not None
    # Zero gradient on BOTH decoys (0 and 2)!
    assert float(g[0, 0].abs().max().item()) == 0.0
    assert float(g[0, 2].abs().max().item()) == 0.0
    # Truth (cand 1): non-zero grad on col 0 (y=1 -> neg grad) and col 1 (y=0 -> pos grad); exact 0 on cols 2,3,4!
    assert float(g[0, 1, 0].item()) < 0.0
    assert float(g[0, 1, 1].item()) > 0.0
    assert float(g[0, 1, 2:].abs().max().item()) == 0.0


def test_fix4_template_match_bias_per_scan_dpmz() -> None:
    """Fix 4 (§2.3): scan 1 (+21.98 Da) aligns with template at scan1_pmz - tmpl_pmz, NOT scan0_pmz - tmpl_pmz!"""
    from casmi.v33.bilateral_pairformer import TemplateMatchBias

    tmb = TemplateMatchBias(n_heads=2, tol_da=0.015, ppm_tol=20.0)
    # Set linear layers to expose shifted_gauss (feature col 1) directly on head 0!
    with torch.no_grad():
        tmb.fc1.weight.zero_()
        tmb.fc1.bias.zero_()
        tmb.fc1.weight[0, 1] = 2.0  # feature col 1 == g_sh (shifted Gaussian match!)
        tmb.fc2.weight.zero_()
        tmb.fc2.bias.zero_()
        tmb.fc2.weight[0, 0] = 1.0

    # Template has precursor 301.10 and peak at 150.00.
    # Query peak 0 (scan 0, pmz=301.10) is at 150.00 (unshifted).
    # Query peak 1 (scan 1, pmz=323.08, +21.98 Da) is at 171.98 (= 150.00 + 21.98, exact shifted match!).
    # Query peak 2 (scan 1, pmz=323.08) is at 190.00 (non-matching).
    peak_mz = torch.tensor([[150.00, 171.98, 190.00]], dtype=torch.float32)
    peak_scan_pmz = torch.tensor([[301.10, 323.08, 323.08]], dtype=torch.float32)
    peak_is_absent = torch.zeros((1, 3), dtype=torch.bool)
    peak_valid = torch.ones((1, 3), dtype=torch.bool)
    tmpl_mz = torch.tensor([[[150.00]]], dtype=torch.float32)
    tmpl_pmz = torch.tensor([[301.10]], dtype=torch.float32)
    tmpl_dpmz_scan0 = torch.tensor([[0.0]], dtype=torch.float32)  # old scalar dpmz from scan 0!
    tmpl_valid = torch.ones((1, 1, 1), dtype=torch.bool)

    bias_per_scan = tmb(
        peak_mz,
        peak_is_absent,
        peak_valid,
        tmpl_mz,
        tmpl_dpmz_scan0,
        tmpl_valid,
        peak_scan_pmz=peak_scan_pmz,
        tmpl_pmz=tmpl_pmz,
    )
    bias_legacy = tmb(peak_mz, peak_is_absent, peak_valid, tmpl_mz, tmpl_dpmz_scan0, tmpl_valid)

    # With per-scan dpmz, scan 1 peak 1 (171.98) hits exact shifted match (bias > 1.5), whereas legacy scalar missed (0.0)!
    assert float(bias_per_scan[0, 0, 1, 0].item()) > 1.5
    assert float(bias_legacy[0, 0, 1, 0].item()) == pytest.approx(0.0, abs=1e-5)
    # Non-matching peak 2 stays near 0.0.
    assert float(bias_per_scan[0, 0, 2, 0].item()) < 1e-3
