from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from casmi.core.chem import MORGAN_BITS, MORGAN_RADIUS, morgan_fingerprints
from casmi.pipeline.crossfit import ROOT


def _load_panel_builder():
    path = ROOT / "scripts/crossfit/build_ranker_panel.py"
    spec = importlib.util.spec_from_file_location("build_ranker_panel", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parser_defaults_v5():
    mod = _load_panel_builder()
    ap = mod.build_parser()

    args_def = ap.parse_args(["--mode", "v32", "--out-dir", "/tmp/out"])
    assert args_def.build_fp is True
    assert args_def.build_peaks is True
    assert args_def.max_peaks == 128
    assert args_def.peak_intensity_frac == pytest.approx(0.75)

    args_off = ap.parse_args(
        [
            "--mode",
            "pretrain24k",
            "--out-dir",
            "/tmp/out",
            "--no-build-fp",
            "--no-build-peaks",
            "--max-peaks",
            "32",
            "--peak-intensity-frac",
            "0.5",
        ]
    )
    assert args_off.build_fp is False
    assert args_off.build_peaks is False
    assert args_off.max_peaks == 32
    assert args_off.peak_intensity_frac == pytest.approx(0.5)


def test_fix_isorefine_mass_and_ppm_pass1_inheritance_and_fallback():
    mod = _load_panel_builder()
    df = pl.DataFrame(
        {
            "query_id": [
                "q1",
                "q1",
                "q1",
                "q1",
                "q1",
                "q2",
                "q2",
                "q2",
                "q2",
                "q3",
                "q3",
                "q3",
            ],
            "formula": [
                "C10H12O2",
                "C10H12O2",
                "C10H12O2",
                "C10H12O2",
                "C10H12O2",
                "C12H16O3",
                "C12H16O3",
                "C12H16O3",
                "C12H16O3",
                "C8H10O",
                "C8H10O",
                "C9H12O",
            ],
            "route": [
                "db",
                "db",
                "brics",
                "isorefine",
                "brics",
                "db",
                "isorefine",
                "brics",
                "isorefine",
                "db",
                "brics",
                "isorefine",
            ],
            "in_isorefine": [0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1],
            "is_c3": [0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1],
            "exact_mass": [
                164.0837,
                164.0839,
                164.0900,
                0.0,
                164.0841,
                208.1099,
                0.0,
                208.1111,
                0.0,
                122.0732,
                122.0732,
                0.0,
            ],
            "log_p_ppm": [
                -1.2,
                -1.6,
                -4.0,
                0.0,
                -2.5,
                -0.8,
                0.0,
                -3.0,
                0.0,
                -1.5,
                -2.5,
                0.0,
            ],
            "log_p_iso": [
                -0.5,
                -0.7,
                -2.0,
                -9.9,
                -0.6,
                -0.3,
                -8.8,
                -0.4,
                -7.7,
                -0.2,
                -0.2,
                -4.4,
            ],
        }
    )

    fixed, stats = mod._fix_isorefine_mass_and_ppm(df)
    assert fixed.columns == df.columns
    assert fixed.schema == df.schema

    assert stats["isorefine_fixed_rows"] == 3
    assert stats["isorefine_unmatched_rows"] == 1
    assert stats["post_fix_c3_zero_ppm_rows"] == 0

    for idx in (0, 1, 2, 4, 5, 7, 9, 10):
        assert fixed["exact_mass"][idx] == pytest.approx(df["exact_mass"][idx])
        assert fixed["log_p_ppm"][idx] == pytest.approx(df["log_p_ppm"][idx])
        assert fixed["log_p_iso"][idx] == pytest.approx(df["log_p_iso"][idx])

    assert fixed["exact_mass"][3] == pytest.approx(164.0838)
    assert fixed["log_p_ppm"][3] == pytest.approx(-1.4)
    assert fixed["log_p_iso"][3] == pytest.approx(-0.6)

    for idx in (6, 8):
        assert fixed["exact_mass"][idx] == pytest.approx(208.1099)
        assert fixed["log_p_ppm"][idx] == pytest.approx(-0.8)
        assert fixed["log_p_iso"][idx] == pytest.approx(-0.3)

    assert fixed["exact_mass"][11] == pytest.approx(122.0732)
    assert fixed["log_p_ppm"][11] == pytest.approx(-1.5)
    assert fixed["log_p_iso"][11] == pytest.approx(-4.4)

    df_nodb = pl.DataFrame(
        {
            "query_id": ["q4", "q4"],
            "formula": ["C6H6", "C6H6"],
            "route": ["brics", "isorefine"],
            "in_isorefine": [0, 1],
            "is_c3": [1, 1],
            "exact_mass": [78.0469, 0.0],
            "log_p_ppm": [-2.2, 0.0],
            "log_p_iso": [-0.9, -5.0],
        }
    )
    fixed_nodb, stats_nodb = mod._fix_isorefine_mass_and_ppm(df_nodb)
    assert stats_nodb == {
        "isorefine_fixed_rows": 1,
        "isorefine_unmatched_rows": 0,
        "post_fix_c3_zero_ppm_rows": 0,
    }
    assert fixed_nodb["exact_mass"][1] == pytest.approx(78.0469)
    assert fixed_nodb["log_p_ppm"][1] == pytest.approx(-2.2)
    assert fixed_nodb["log_p_iso"][1] == pytest.approx(-0.9)


def test_build_aligned_fps_complete_and_fail_closed(tmp_path: Path):
    mod = _load_panel_builder()

    cached_smi = "CCO"
    cached_u8 = np.ascontiguousarray(morgan_fingerprints([cached_smi], workers=1), dtype=np.uint64).view(np.uint8)
    cached_pop = mod.POPCNT_LUT[cached_u8].sum(axis=1, dtype=np.int16)
    cache_path = tmp_path / "fp_cache.npz"
    np.savez(
        cache_path,
        smiles=np.array([cached_smi, "CCC"], dtype=object),
        fp_u8=np.vstack([cached_u8, np.zeros((1, 256), dtype=np.uint8)]),
        fp_pop=np.array([cached_pop[0], 0], dtype=np.int16),
    )

    unkekulizable = (
        "CCc1c(C)c2c3c(C)c(C)c4c5c6c7c(c(C)c(C)c8c9c(C)c(C)c%10c%11c(C)c(C)c(C)c%12cc%13"
        "c(C)c(C)c(C)c%14c1c1c2c(c9c%10c1c(c%12%11)c%13%14)c(c78)c53)C(C)(C)CC6(C)CC4(C)C"
    )
    df_ok = pl.DataFrame(
        {
            "smiles": [cached_smi, "CCC", "c1ccccc1", unkekulizable],
            "metric_key": ["MK0", "MK1", "MK2", "MK3"],
        }
    )
    u8, pop, stats = mod._build_aligned_fps(df_ok, [cache_path], build_missing=True, workers=1)
    assert u8.shape == (4, 256)
    assert pop.shape == (4,)
    assert (pop > 0).all()
    assert stats["fp_coverage"] == pytest.approx(1.0)
    assert stats["fp_matched_rows"] == 4
    assert stats["fp_zero_pop_rows"] == 0
    assert stats["fp_from_cache"] == 1
    assert stats["fp_from_rdkit"] == 3

    df_bad = pl.DataFrame(
        {
            "smiles": [cached_smi, "NOT_A_VALID_SMILES", "C(C"],
            "metric_key": ["MK0", "MK_BAD1", "MK_BAD2"],
        }
    )
    with pytest.raises(RuntimeError, match="incomplete fingerprints: 2/3") as exc_info:
        mod._build_aligned_fps(df_bad, [cache_path], build_missing=True, workers=1)
    assert "MK_BAD1" in str(exc_info.value)
    assert "NOT_A_VALID_SMILES" in str(exc_info.value)

    _, pop_allowed, stats_allowed = mod._build_aligned_fps(
        df_bad, [cache_path], build_missing=True, allow_missing_fp=True, workers=1
    )
    assert pop_allowed.tolist() == [int(cached_pop[0]), 0, 0]
    assert stats_allowed["fp_zero_pop_rows"] == 2
    assert stats_allowed["fp_matched_rows"] == 1


def test_build_aligned_peaks_with_ref_selection_suffix_and_masking(tmp_path: Path):
    mod = _load_panel_builder()
    max_peaks = 64

    p_big = 80
    w_big = np.linspace(0.1, 1.0, p_big, dtype=np.float32)
    w_big[5] = 2.0
    w_big[10] = 2.0
    w_big[15] = 2.0
    mz_big = np.linspace(100.0, 500.0, p_big, dtype=np.float32)
    mz_big[5] = 300.0
    mz_big[10] = 300.0
    mz_big[15] = 250.0
    pf_big = np.arange(p_big * 10, dtype=np.float32).reshape(p_big, 10) / 100.0
    pf_big[5, 0] = np.nan

    mk_big = ["K_B1_INV", "K_B1_2", "K_B1_0", "K_B1_NANLL"]
    ll_big = np.full((4, p_big), 1.5, dtype=np.float16)
    ll_big[0, :] = -20.0
    ll_big[1, :] = 2.25
    ll_big[2, :] = np.arange(p_big, dtype=np.float32).astype(np.float16) / np.float16(10.0)
    ll_big[2, 5] = np.float16(np.inf)
    exp_big = np.full((4, p_big), 0.5, dtype=np.float16)
    llr_big = np.full((4, p_big), 0.75, dtype=np.float16)
    mat_big = np.ones((4, p_big), dtype=np.float16)
    ref_big = np.full((4, p_big, 4), 0.25, dtype=np.float16)
    ref_big[0, :, :] = 9.0
    ref_big[2, 5, 1] = np.float16(np.nan)

    item_b1 = {
        "query_id": "ex_enveda_series:71",
        "mol_id": 71,
        "metric_keys": mk_big,
        "peak_mz": mz_big,
        "peak_feat": pf_big,
        "peak_w_safe": w_big,
        "peak_ll": ll_big,
        "peak_explained": exp_big,
        "peak_llr": llr_big,
        "peak_matched": mat_big,
        "ref_peak_feat": ref_big,
        "cand_valid": np.array([False, True, True, True], dtype=bool),
        "ll_fwd": np.array([-10000.0, -5.0, -3.0, np.nan], dtype=np.float32),
    }

    p_small = 10
    w_small = np.array([-0.5, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6], dtype=np.float32)
    mz_small = np.linspace(50.0, 140.0, p_small, dtype=np.float32)
    pf_small = np.ones((p_small, 10), dtype=np.float32) * 0.5

    item_b2_c3 = {
        "query_id": "w1:28137:c3",
        "mol_id": 28137,
        "metric_keys": ["K_B2_A", "K_B2_B"],
        "peak_mz": mz_small,
        "peak_feat": pf_small * 9.0,
        "peak_w_safe": w_small,
        "peak_ll": np.full((2, p_small), -9.0, dtype=np.float16),
        "peak_explained": np.full((2, p_small), 0.0, dtype=np.float16),
        "peak_llr": np.full((2, p_small), 0.0, dtype=np.float16),
        "peak_matched": np.zeros((2, p_small), dtype=np.float16),
        "ref_peak_feat": np.full((2, p_small, 4), 8.0, dtype=np.float16),
        "cand_valid": np.array([True, True], dtype=bool),
        "ll_fwd": np.array([-1.0, -2.0], dtype=np.float32),
    }
    item_b2_exact = {
        "query_id": "w1:28137",
        "mol_id": 28137,
        "metric_keys": ["K_B2_B", "K_B2_A"],
        "peak_mz": mz_small,
        "peak_feat": pf_small,
        "peak_w_safe": w_small,
        "peak_ll": np.vstack([np.full(p_small, 3.5, dtype=np.float16), np.full(p_small, 4.5, dtype=np.float16)]),
        "peak_explained": np.ones((2, p_small), dtype=np.float16),
        "peak_llr": np.full((2, p_small), 0.5, dtype=np.float16),
        "peak_matched": np.ones((2, p_small), dtype=np.float16),
        "ref_peak_feat": np.full((2, p_small, 4), 1.25, dtype=np.float16),
        "cand_valid": np.array([True, True], dtype=bool),
        "ll_fwd": np.array([-2.0, -1.0], dtype=np.float32),
    }

    c0 = tmp_path / "chunk_0.pt"
    c1 = tmp_path / "chunk_1.pt"
    torch.save([item_b1, item_b2_c3], c0)
    torch.save([item_b2_exact], c1)

    df = pl.DataFrame(
        {
            "bag": [10, 10, 10, 10, 20, 20],
            "query_id": [
                "ex_enveda_series:71:c3",
                "ex_enveda_series:71:c3",
                "ex_enveda_series:71:c3",
                "ex_enveda_series:71:c3",
                "w1:28137",
                "w1:28137",
            ],
            "metric_key": ["K_B1_0", "K_B1_INV", "K_B1_2", "K_B1_NANLL", "K_B2_A", "K_B2_B"],
        }
    )

    out_dir = tmp_path / "out_v32"
    stats = mod._build_aligned_peaks(df, [c0, c1], out_dir=out_dir, max_peaks=max_peaks)

    assert stats["peaks_built"] is True
    assert stats["max_peaks"] == 64
    assert stats["peak_selection"] == "hybrid_w75_disc25"
    assert stats["peak_intensity_frac"] == pytest.approx(0.75)
    assert stats["has_ref_peaks"] is True
    assert stats["peak_bags_total"] == 2
    assert stats["peak_bags_matched"] == 2
    assert stats["peak_rows_total"] == 6
    assert stats["peak_rows_matched"] == 6
    assert stats["peak_rows_valid"] == 4

    peak_cand = np.load(out_dir / "peak_cand.npy")
    peak_valid = np.load(out_dir / "peak_cand_valid.npy")
    ref_cand = np.load(out_dir / "ref_peak_cand.npy")
    bag_ids = np.load(out_dir / "peak_bag_ids.npy")
    bag_feat = np.load(out_dir / "peak_bag_feat.npy")

    assert peak_cand.shape == (6, 64, 4) and peak_cand.dtype == np.float16
    assert peak_valid.shape == (6,) and peak_valid.dtype == bool
    assert ref_cand.shape == (6, 64, 4) and ref_cand.dtype == np.float16
    assert np.array_equal(bag_ids, np.array([10, 20], dtype=np.int64))
    assert bag_feat.shape == (2, 64, 12) and bag_feat.dtype == np.float16

    assert np.isfinite(peak_cand).all()
    assert np.isfinite(ref_cand).all()
    assert np.isfinite(bag_feat).all()

    assert peak_valid.tolist() == [True, False, True, False, True, True]

    assert np.all(peak_cand[1] == 0.0)
    assert np.all(ref_cand[1] == 0.0)
    assert np.all(peak_cand[3] == 0.0)
    assert np.all(ref_cand[3] == 0.0)

    cand_ok_big = np.array([False, True, True, False], dtype=bool)
    exp_sel = mod._select_informative_peaks(w_big, mz_big, ll_big, cand_ok_big, max_peaks)
    assert 5 in exp_sel and 10 in exp_sel and 15 in exp_sel
    assert 0 in exp_sel
    pos5 = int(np.flatnonzero(exp_sel == 5)[0])
    assert bag_feat[0, pos5, 0] == 0.0
    assert peak_cand[0, pos5, 0] == 0.0
    assert ref_cand[0, pos5, 1] == 0.0
    other_pos = 0 if pos5 != 0 else 1
    assert float(peak_cand[0, other_pos, 0]) == pytest.approx(float(ll_big[2, exp_sel[other_pos]]), abs=1e-2)
    assert float(peak_cand[2, 0, 0]) == pytest.approx(2.25, abs=1e-2)
    assert np.all(bag_feat[0, :, 11] == 1.0)

    assert float(peak_cand[4, 0, 0]) == pytest.approx(4.5, abs=1e-2)
    assert float(peak_cand[5, 0, 0]) == pytest.approx(3.5, abs=1e-2)
    assert float(ref_cand[4, 0, 0]) == pytest.approx(1.25, abs=1e-2)
    assert float(bag_feat[1, 0, 0]) == pytest.approx(0.5, abs=1e-2)
    assert np.all(peak_cand[4, p_small:, :] == 0.0)
    assert np.all(ref_cand[4, p_small:, :] == 0.0)
    assert np.all(bag_feat[1, :p_small, 11] == 1.0)
    assert np.all(bag_feat[1, p_small:, 11] == 0.0)
    assert np.all(bag_feat[1, p_small:, :11] == 0.0)
    assert float(bag_feat[1, 0, 10]) == pytest.approx(0.0, abs=1e-3)
    assert float(bag_feat[1, 9, 10]) == pytest.approx(float(np.log1p(1.6)), abs=1e-2)


def test_build_aligned_peaks_without_ref_and_prefix(tmp_path: Path):
    mod = _load_panel_builder()
    p_len = 6
    pt_path = tmp_path / "part-000.pt"
    payload = {
        "bags": [
            {
                "query_id": "pt:500:c3",
                "mol_id": 500,
                "metric_keys": ["MK_SECOND", "MK_FIRST"],
                "peak_mz": np.linspace(80.0, 130.0, p_len, dtype=np.float32),
                "peak_feat": np.ones((p_len, 10), dtype=np.float32),
                "peak_w_safe": np.linspace(0.1, 0.6, p_len, dtype=np.float32),
                "peak_ll": np.vstack([np.full(p_len, -1.0, dtype=np.float16), np.full(p_len, -2.0, dtype=np.float16)]),
                "peak_explained": np.ones((2, p_len), dtype=np.float16),
                "peak_llr": np.zeros((2, p_len), dtype=np.float16),
                "peak_matched": np.array([[True, False, True, False, True, False], [False, True, False, True, False, True]], dtype=bool),
                "cand_valid": np.array([True, True], dtype=bool),
                "ll_fwd": np.array([-3.0, -4.0], dtype=np.float32),
            }
        ],
        "stats": {},
    }
    torch.save(payload, pt_path)

    df = pl.DataFrame(
        {
            "bag": [99, 99, 99],
            "query_id": ["pt:500:c3", "pt:500:c3", "pt:500:c3"],
            "metric_key": ["MK_FIRST", "MK_SECOND", "MK_MISSING"],
        }
    )
    out_dir = tmp_path / "out_pre"
    stats = mod._build_aligned_peaks(df, [pt_path], out_dir=out_dir, prefix="eval_1012_zeroshot", max_peaks=16)

    assert stats["has_ref_peaks"] is False
    assert stats["peak_bags_matched"] == 1
    assert stats["peak_rows_matched"] == 2
    assert stats["peak_rows_valid"] == 2
    assert not (out_dir / "eval_1012_zeroshot_ref_peak_cand.npy").exists()

    peak_cand = np.load(out_dir / "eval_1012_zeroshot_peak_cand.npy")
    peak_valid = np.load(out_dir / "eval_1012_zeroshot_peak_cand_valid.npy")
    bag_ids = np.load(out_dir / "eval_1012_zeroshot_peak_bag_ids.npy")
    bag_feat = np.load(out_dir / "eval_1012_zeroshot_peak_bag_feat.npy")

    assert peak_cand.shape == (3, 16, 4)
    assert peak_valid.tolist() == [True, True, False]
    assert np.array_equal(bag_ids, np.array([99], dtype=np.int64))
    assert float(peak_cand[0, 0, 0]) == pytest.approx(-2.0, abs=1e-2)
    assert float(peak_cand[1, 0, 0]) == pytest.approx(-1.0, abs=1e-2)
    assert peak_cand[0, :p_len, 3].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert peak_cand[1, :p_len, 3].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert np.all(peak_cand[2] == 0.0)
    assert np.all(bag_feat[0, :p_len, 11] == 1.0)
    assert np.all(bag_feat[0, p_len:, 11] == 0.0)


def test_select_informative_peaks_hybrid_picks_intensity_and_disagreement():
    mod = _load_panel_builder()
    p_total = 20
    pw = np.linspace(0.01, 0.20, p_total, dtype=np.float32)
    pw[14:] = np.linspace(10.0, 15.0, 6, dtype=np.float32)
    mz = np.linspace(100.0, 290.0, p_total, dtype=np.float32)

    peak_ll = np.full((4, p_total), -1.0, dtype=np.float32)
    peak_ll[:, 2] = np.array([-12.0, 0.0, -12.0, 0.0], dtype=np.float32)
    peak_ll[:, 5] = np.array([-8.0, 0.0, -8.0, 0.0], dtype=np.float32)
    cand_valid = np.array([True, True, True, True], dtype=bool)

    sel = mod._select_informative_peaks(pw, mz, peak_ll, cand_valid, max_peaks=8, intensity_frac=0.75)
    assert sel.dtype == np.int64
    assert np.array_equal(sel, np.array([2, 5, 14, 15, 16, 17, 18, 19], dtype=np.int64))

    sel_pure_int = mod._select_informative_peaks(pw, mz, peak_ll, cand_valid, max_peaks=8, intensity_frac=1.0)
    assert np.array_equal(sel_pure_int, np.array([12, 13, 14, 15, 16, 17, 18, 19], dtype=np.int64))

    sel_all = mod._select_informative_peaks(pw, mz, peak_ll, cand_valid, max_peaks=32, intensity_frac=0.75)
    assert np.array_equal(sel_all, np.arange(p_total, dtype=np.int64))


def test_select_informative_peaks_ignores_invalid_clamps_and_is_permutation_invariant():
    mod = _load_panel_builder()
    p_total = 16
    pw = np.linspace(0.1, 1.6, p_total, dtype=np.float32)
    pw[10:] = np.linspace(10.0, 15.0, 6, dtype=np.float32)
    mz = np.linspace(50.0, 200.0, p_total, dtype=np.float32)

    peak_ll = np.full((6, p_total), 0.1, dtype=np.float16)
    cand_valid = np.array([False, True, True, False, True, True], dtype=bool)

    peak_ll[0, 1] = np.float16(-20.0)
    peak_ll[3, 1] = np.float16(np.inf)

    peak_ll[cand_valid, 3] = np.float16(np.nan)

    peak_ll[cand_valid, 4] = np.array([np.nan, 2.0, np.nan, np.nan], dtype=np.float16)

    peak_ll[cand_valid, 6] = np.array([1.0, 1.0, np.inf, -np.inf], dtype=np.float16)

    peak_ll[cand_valid, 7] = np.array([-5.0, 5.0, -5.0, 5.0], dtype=np.float16)

    peak_ll[cand_valid, 8] = np.array([-10.0, 8.0, -10.0, 8.0], dtype=np.float16)

    sel = mod._select_informative_peaks(pw, mz, peak_ll, cand_valid, max_peaks=8, intensity_frac=0.75)
    assert np.array_equal(sel, np.array([7, 8, 10, 11, 12, 13, 14, 15], dtype=np.int64))

    peak_ll_clean_inv = peak_ll.copy()
    peak_ll_clean_inv[~cand_valid, :] = np.float16(0.1)
    sel_clean = mod._select_informative_peaks(pw, mz, peak_ll_clean_inv, cand_valid, max_peaks=8, intensity_frac=0.75)
    assert np.array_equal(sel, sel_clean)

    rng = np.random.default_rng(2026)
    for _ in range(20):
        perm = rng.permutation(len(cand_valid))
        sel_perm = mod._select_informative_peaks(
            pw,
            mz,
            peak_ll[perm],
            cand_valid[perm],
            max_peaks=8,
            intensity_frac=0.75,
        )
        assert np.array_equal(sel_perm, sel)

    sel_one_valid = mod._select_informative_peaks(
        pw,
        mz,
        peak_ll,
        np.array([False, True, False, False, False, False], dtype=bool),
        max_peaks=8,
        intensity_frac=0.75,
    )
    assert np.array_equal(sel_one_valid, np.arange(8, 16, dtype=np.int64))

    sel_zero_valid = mod._select_informative_peaks(
        pw,
        mz,
        peak_ll,
        np.zeros(6, dtype=bool),
        max_peaks=8,
        intensity_frac=0.75,
    )
    assert np.array_equal(sel_zero_valid, np.arange(8, 16, dtype=np.int64))


def test_parser_query_z_rank_args():
    mod = _load_panel_builder()
    ap = mod.build_parser()

    args_def = ap.parse_args(["--mode", "v32", "--out-dir", "/tmp/out"])
    assert args_def.query_z_rank_cache is None
    assert args_def.require_query_z_rank is False
    assert args_def.pack_query_z_rank_only is None

    args_qzr = ap.parse_args(
        [
            "--pack-query-z-rank-only",
            "/tmp/panel.parquet",
            "--query-z-rank-cache",
            "/tmp/c1.npz",
            "--query-z-rank-cache",
            "/tmp/c2.npz",
            "--require-query-z-rank",
        ]
    )
    assert args_qzr.pack_query_z_rank_only == Path("/tmp/panel.parquet")
    assert args_qzr.query_z_rank_cache == [Path("/tmp/c1.npz"), Path("/tmp/c2.npz")]
    assert args_qzr.require_query_z_rank is True


def test_pack_query_z_rank_panel_stem_and_alignment(tmp_path: Path):
    mod = _load_panel_builder()
    rng = np.random.default_rng(1234)
    z0 = rng.normal(size=MORGAN_BITS).astype(np.float32)
    z1 = rng.normal(size=MORGAN_BITS).astype(np.float32)
    z2 = rng.normal(size=MORGAN_BITS).astype(np.float32)

    c0 = tmp_path / "cache_a.npz"
    c1 = tmp_path / "cache_b.npz"
    np.savez(c0, mol_ids=np.array([501, 502], dtype=np.int64), z_rank=np.stack([z0, z1], axis=0))
    np.savez(c1, mol_ids=np.array([502, 503], dtype=np.int64), z_rank=np.stack([z1, z2], axis=0))

    panel_dir = tmp_path / "run_panel"
    panel_dir.mkdir()
    panel_path = panel_dir / "panel.parquet"
    pl.DataFrame(
        {
            "bag": [30, 30, 10, 10, 20],
            "mol_id": [503, 503, 501, 501, 502],
            "metric_key": ["K0", "K1", "K2", "K3", "K4"],
        }
    ).write_parquet(panel_path)

    res = mod.pack_query_z_rank(panel_path, [c0, c1], require_all=True)
    assert res["n_bags"] == 3
    assert res["n_matched"] == 3
    assert res["coverage"] == pytest.approx(1.0)
    assert res["paths"] == {
        "query_z_rank": str(panel_dir / "query_z_rank.npy"),
        "query_z_rank_bag_ids": str(panel_dir / "query_z_rank_bag_ids.npy"),
        "query_z_rank_valid": str(panel_dir / "query_z_rank_valid.npy"),
    }

    qzr = np.load(panel_dir / "query_z_rank.npy")
    bids = np.load(panel_dir / "query_z_rank_bag_ids.npy")
    valid = np.load(panel_dir / "query_z_rank_valid.npy")

    assert qzr.shape == (3, MORGAN_BITS) and qzr.dtype == np.float32
    assert bids.shape == (3,) and bids.dtype == np.int64
    assert valid.shape == (3,) and valid.dtype == np.bool_
    assert np.array_equal(bids, np.array([30, 10, 20], dtype=np.int64))
    assert valid.tolist() == [True, True, True]
    assert np.array_equal(qzr[0], z2)
    assert np.array_equal(qzr[1], z0)
    assert np.array_equal(qzr[2], z1)


def test_pack_query_z_rank_alternate_stem_partial_and_fail_closed(tmp_path: Path):
    mod = _load_panel_builder()
    rng = np.random.default_rng(5678)
    z0 = rng.normal(size=MORGAN_BITS).astype(np.float32)
    z1 = rng.normal(size=MORGAN_BITS).astype(np.float32)
    z_nan = rng.normal(size=MORGAN_BITS).astype(np.float32)
    z_nan[17] = np.nan

    cache_path = tmp_path / "cache.npz"
    np.savez(
        cache_path,
        mol_ids=np.array([101, 102, 103], dtype=np.int64),
        z_rank=np.stack([z0, z1, z_nan], axis=0),
    )

    eval_path = tmp_path / "eval_sub.parquet"
    pl.DataFrame(
        {
            "bag": [1, 1, 2, 3, 4],
            "mol_id": [101, 101, 102, 103, 104],
            "metric_key": ["A", "B", "C", "D", "E"],
        }
    ).write_parquet(eval_path)

    with pytest.raises(ValueError, match="2/4"):
        mod.pack_query_z_rank(eval_path, [cache_path], require_all=True)
    assert not (tmp_path / "eval_sub_query_z_rank.npy").exists()

    res = mod.pack_query_z_rank(eval_path, [cache_path], require_all=False)
    assert res["n_bags"] == 4
    assert res["n_matched"] == 2
    assert res["coverage"] == pytest.approx(0.5)
    assert res["paths"] == {
        "query_z_rank": str(tmp_path / "eval_sub_query_z_rank.npy"),
        "query_z_rank_bag_ids": str(tmp_path / "eval_sub_query_z_rank_bag_ids.npy"),
        "query_z_rank_valid": str(tmp_path / "eval_sub_query_z_rank_valid.npy"),
    }

    qzr = np.load(tmp_path / "eval_sub_query_z_rank.npy")
    bids = np.load(tmp_path / "eval_sub_query_z_rank_bag_ids.npy")
    valid = np.load(tmp_path / "eval_sub_query_z_rank_valid.npy")

    assert qzr.shape == (4, MORGAN_BITS) and qzr.dtype == np.float32
    assert np.array_equal(bids, np.array([1, 2, 3, 4], dtype=np.int64))
    assert valid.tolist() == [True, True, False, False]
    assert np.array_equal(qzr[0], z0)
    assert np.array_equal(qzr[1], z1)
    assert np.all(qzr[2] == 0.0)
    assert np.all(qzr[3] == 0.0)

    conflict_cache = tmp_path / "conflict.npz"
    np.savez(
        conflict_cache,
        mol_ids=np.array([101], dtype=np.int64),
        z_rank=(z0 + 1.0)[None, :],
    )
    with pytest.raises(ValueError, match="conflicting z_rank"):
        mod.pack_query_z_rank(eval_path, [cache_path, conflict_cache])

    bad_dim_cache = tmp_path / "bad_dim.npz"
    np.savez(
        bad_dim_cache,
        mol_ids=np.array([101], dtype=np.int64),
        z_rank=np.zeros((1, 1024), dtype=np.float32),
    )
    with pytest.raises(ValueError, match=str(MORGAN_BITS)):
        mod.pack_query_z_rank(eval_path, [bad_dim_cache])


def test_pack_query_z_rank_big_endian_fp_bit_alignment(tmp_path: Path):
    mod = _load_panel_builder()
    smiles = ["CCO", "c1ccccc1", "CC(=O)O", "CCN"]
    df = pl.DataFrame(
        {
            "bag": [100, 100, 200, 200],
            "mol_id": [9001, 9001, 9002, 9002],
            "smiles": smiles,
            "metric_key": ["M0", "M1", "M2", "M3"],
        }
    )
    panel_path = tmp_path / "panel.parquet"
    df.write_parquet(panel_path)

    fp_u8, fp_pop, _ = mod._build_aligned_fps(df, [], build_missing=True, workers=1)
    assert (fp_pop > 0).all()

    bit_idx = np.arange(MORGAN_BITS, dtype=np.float32)
    z_bag0 = (np.sin(bit_idx * 0.13) + 0.001 * bit_idx).astype(np.float32)
    z_bag1 = (np.cos(bit_idx * 0.29) - 0.002 * (bit_idx % 8)).astype(np.float32)
    cache_path = tmp_path / "qzr_bits.npz"
    np.savez(
        cache_path,
        mol_ids=np.array([9001, 9002], dtype=np.int64),
        z_rank=np.stack([z_bag0, z_bag1], axis=0),
    )

    mod.pack_query_z_rank(panel_path, [cache_path], require_all=True)
    packed_z = np.load(tmp_path / "query_z_rank.npy")
    packed_bids = np.load(tmp_path / "query_z_rank_bag_ids.npy")
    assert np.array_equal(packed_bids, np.array([100, 200], dtype=np.int64))

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    unpacked_big = np.unpackbits(fp_u8, axis=1, bitorder="big").astype(np.float32)
    unpacked_little = np.unpackbits(fp_u8, axis=1, bitorder="little").astype(np.float32)
    bag_indices = [0, 0, 1, 1]
    expected_zs = [z_bag0, z_bag1]
    for row_i, (smi, bi) in enumerate(zip(smiles, bag_indices, strict=True)):
        rd_bits = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi)).astype(np.float32)
        assert np.array_equal(unpacked_big[row_i], rd_bits)
        expected_dot = float(rd_bits @ expected_zs[bi])
        got_big = float(unpacked_big[row_i] @ packed_z[bi])
        got_little = float(unpacked_little[row_i] @ packed_z[bi])
        assert got_big == pytest.approx(expected_dot, rel=1e-6, abs=1e-5)
        assert got_little != pytest.approx(expected_dot, abs=1e-3)


def test_cli_pack_query_z_rank_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    mod = _load_panel_builder()
    z = np.linspace(-1.0, 1.0, MORGAN_BITS, dtype=np.float32)[None, :]
    cache_path = tmp_path / "cli_cache.npz"
    np.savez(cache_path, mol_ids=np.array([77], dtype=np.int64), z_rank=z)

    panel_path = tmp_path / "panel.parquet"
    pl.DataFrame({"bag": [7, 7], "mol_id": [77, 77], "metric_key": ["X", "Y"]}).write_parquet(panel_path)

    rc = mod.main(
        [
            "--pack-query-z-rank-only",
            str(panel_path),
            "--query-z-rank-cache",
            str(cache_path),
            "--require-query-z-rank",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_bags"] == 1
    assert payload["n_matched"] == 1
    assert payload["coverage"] == pytest.approx(1.0)
    assert Path(payload["paths"]["query_z_rank"]).is_file()
    assert np.array_equal(np.load(tmp_path / "query_z_rank.npy"), z)
