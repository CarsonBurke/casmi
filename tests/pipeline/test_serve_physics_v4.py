from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import ELECTRON, PROTON, metric_key, parse_adduct
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.inverse.bag import spectra as bag_sp
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.isophys.config import DEFAULT_ADDUCTS
from casmi.models.isophys.data import extract_bag_from_raw_scans
from casmi.pipeline.crossfit import c1_gate, c3_gate, catalogue
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
from casmi.pipeline.crossfit.serve import _load_smiles_lookup
from casmi.pipeline.crossfit.serve_physics import (
    InstrumentCalibration,
    apply_calibration_to_dataframe,
    collect_self_calibration_signals,
    estimate_stage1_mode_ppm,
    fit_instrument_calibration,
    is_multimer_adduct,
    reconcile_bag_neutral_mass,
)
from tests.pipeline.test_unified_ensemble import _build_full_bag_static, _make_tiny_bag_model


def test_dimer_exclusion_fallback_and_iso_guard() -> None:
    m0 = 312.1362
    pa_h = parse_adduct("[M+H]+")
    pa_na = parse_adduct("[M+Na]+")
    pa_2na = parse_adduct("[2M+Na]+")
    pa_2h = parse_adduct("[2M+H]+")
    assert pa_h is not None and pa_na is not None and pa_2na is not None and pa_2h is not None
    assert is_multimer_adduct("[2M+Na]+")
    assert is_multimer_adduct("[2M+H]+")
    assert is_multimer_adduct("[2M-H]-")
    assert not is_multimer_adduct("[M+H]+")
    assert not is_multimer_adduct("[M+Cl]-")

    pmz_2na = pa_2na.ion_mz(m0)
    pmz_h = pa_h.ion_mz(m0)
    pmz_oov = m0 + 78.9183
    df_mixed = pl.DataFrame(
        [
            {
                "molecule_id": "M_MIX",
                "precursor_mz": pmz_2na,
                "adduct": "[2M+Na]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [120.0, pmz_2na, pmz_2na + bag_sp.C13],
                "ms2_normalized_intensities": [0.5, 1.0, 0.45],
                "base_peak_intensity": 1000.0,
            },
            {
                "molecule_id": "M_MIX",
                "precursor_mz": pmz_h,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [120.0, pmz_h, pmz_h + bag_sp.C13],
                "ms2_normalized_intensities": [0.5, 1.0, 0.21],
                "base_peak_intensity": 500.0,
            },
            {
                "molecule_id": "M_MIX",
                "precursor_mz": pa_2h.ion_mz(m0),
                "adduct": "[2M+H]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 40.0,
                "ms2_mzs": [120.0, 200.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "base_peak_intensity": 900.0,
            },
            {
                "molecule_id": "M_MIX",
                "precursor_mz": pmz_oov,
                "adduct": "[M+Br]-",
                "ionization_mode": "negative",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [120.0, pmz_oov, pmz_oov + bag_sp.C13, pmz_oov + 1.9979],
                "ms2_normalized_intensities": [0.5, 1.0, 0.20, 0.97],
                "base_peak_intensity": 400.0,
            },
        ]
    )
    sel_small = cf_inf._select_bag_scans(df_mixed, [0, 1, 2], 7)
    assert sel_small == [1]

    df_dim_only = df_mixed.filter(pl.col("adduct").str.starts_with("[2M"))
    sel_dim = cf_inf._select_bag_scans(df_dim_only, [0, 1], 7)
    assert sel_dim == [0, 1]

    m_chim = 210.0892
    df_chim_dim = pl.DataFrame(
        [
            {
                "molecule_id": "M_CD",
                "precursor_mz": pa_2na.ion_mz(m0),
                "adduct": "[2M+Na]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [120.0, 200.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "base_peak_intensity": 1000.0,
            },
            {
                "molecule_id": "M_CD",
                "precursor_mz": pa_2h.ion_mz(m0),
                "adduct": "[2M+H]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 40.0,
                "ms2_mzs": [120.0, 200.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "base_peak_intensity": 900.0,
            },
            {
                "molecule_id": "M_CD",
                "precursor_mz": pa_h.ion_mz(m_chim),
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [100.0, 150.0],
                "ms2_normalized_intensities": [0.5, 1.0],
                "base_peak_intensity": 400.0,
            },
        ]
    )
    assert cf_inf._select_bag_scans(df_chim_dim, [0, 1, 2], 7, target_mass=m0) == [0, 1]
    assert cf_inf._select_bag_scans(df_chim_dim, [0, 1, 2], 7, target_mass=m_chim) == [2]

    adducts = list(DEFAULT_ADDUCTS)
    sp_b, neu_b = cf_inf._pack_bag_scans(df_mixed, adducts, max_peaks=96, above_precursor_da=2.5)
    assert not bool(sp_b.scan_iso_ok[0])
    assert bool(sp_b.scan_iso_ok[1])
    assert not bool(sp_b.scan_iso_ok[2])
    assert not bool(sp_b.scan_iso_ok[3])
    assert float(sp_b.raw_iso_table[0].sum()) == 0.0
    assert float(sp_b.raw_iso_table[3].sum()) == 0.0
    assert float(sp_b.raw_iso_table[1, 1]) == pytest.approx(0.21, abs=1e-3)
    assert neu_b[0] == pytest.approx(m0, abs=1e-5)
    assert neu_b[1] == pytest.approx(m0, abs=1e-5)

    us = bag_sp.UnitShape(1, 1, 128, cross_peaks=16)
    v = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sc = np.full((1, bag_sp.MAX_SCANS), -1, np.int32)
    sc[0, 0] = 0
    bag_sp.units(sp_b, us, v, sc, np.array([m0]), True, 128, raw_iso=True, raw_iso_m2=True)
    assert not bool(v["sc_iso_ok"][0])

    sp_srv, _, _, _ = bag_serve._pack_test_spectra(df_mixed, adducts)
    assert not bool(sp_srv.scan_iso_ok[0])
    assert bool(sp_srv.scan_iso_ok[1])
    assert not bool(sp_srv.scan_iso_ok[3])
    assert float(sp_srv.raw_iso_table[0].sum()) == 0.0
    assert float(sp_srv.raw_iso_table[3].sum()) == 0.0


def test_weighted_neutral_mass_consensus_and_multi_adduct_windowing(tmp_path: Path) -> None:
    m_true = 551.3940
    pa_h = parse_adduct("[M+H]+")
    pa_na = parse_adduct("[M+Na]+")
    assert pa_h is not None and pa_na is not None

    pmz_h = pa_h.ion_mz(m_true)
    pmz_na = pa_na.ion_mz(m_true)

    prim, alts, rec_adds = reconcile_bag_neutral_mass(
        [pmz_h, pmz_na],
        ["[M+H]+", "[M+H]+"],
        ["positive", "positive"],
        [40, 40],
    )
    assert prim == pytest.approx(m_true, abs=1e-4)
    assert rec_adds[1] == "[M+Na]+"
    assert alts == []

    prim_chim, alts_chim, _ = reconcile_bag_neutral_mass(
        [394.1427 + PROTON, 394.1427 + PROTON, 256.0327 + PROTON],
        ["[M+H]+", "[M+H]+", "[M+H]+"],
        ["positive", "positive", "positive"],
        [50, 50, 10],
    )
    assert prim_chim == pytest.approx(394.1427, abs=1e-4)
    assert any(abs(a - 256.0327) < 1e-3 for a in alts_chim)

    m_bet_cat = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("C[N+](C)(C)CC(=O)O")))
    m_bet_zwit = float(Descriptors.ExactMolWt(Chem.MolFromSmiles("C[N+](C)(C)CC(=O)[O-]")))
    pa_mplus = parse_adduct("[M]+")
    assert pa_mplus is not None
    prim_cat, alts_cat, _ = reconcile_bag_neutral_mass(
        [m_bet_cat],
        ["[M]+"],
        ["positive"],
        [30],
    )
    assert prim_cat == pytest.approx(pa_mplus.neutral_mass(m_bet_cat), abs=1e-5)
    assert len(alts_cat) == 1
    assert alts_cat[0] == pytest.approx(m_bet_zwit, abs=1e-5)

    smis = ["CCCCO", "CCCCCC=O"]
    m_small = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[0])))
    m_big = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[1])))
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_alt"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(3, adducts)
    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m_small + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [41.04, 57.07],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q0",
                "precursor_mz": m_big + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [43.05, 71.09],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
        ]
    )
    sp_q, _, _, _ = bag_serve._pack_test_spectra(df_q, adducts)
    scans = np.full((1, bag_sp.MAX_SCANS), -1, np.int32)
    scans[0, 0] = 0
    alt_sc = np.full(bag_sp.MAX_SCANS, -1, np.int32)
    alt_sc[0] = 1
    exp_sc, exp_m, groups = bag_serve._expand_multi_hypothesis_queries(
        scans, np.array([m_small]), [[m_big]], alt_scans=[[alt_sc]]
    )
    assert groups == [[0, 1]]
    assert int(exp_sc[0, 0]) == 0 and int(exp_sc[1, 0]) == 1
    assert float(exp_m[1]) == pytest.approx(m_big)

    m_r, m_s, m_x, m_p = bag_serve._merge_multi_hypothesis_results(
        [[0, 1]],
        [np.array([10, 11], dtype=np.int64), np.array([12], dtype=np.int64)],
        [np.array([2.0, float("nan")], dtype=np.float64), np.array([1.8], dtype=np.float64)],
        [np.array([0.0, 5.0], dtype=np.float64), np.array([1.5], dtype=np.float64)],
        [np.array([0.0, 0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)],
        alpha_prior=0.0,
        w_cross=1.0,
        both_top=False,
        topk=1,
    )
    assert m_r[0].tolist() == [12]
    assert np.isfinite(m_s[0]).all() and np.isfinite(m_x[0]).all()

    try:
        eng = bag_serve.ServeEngine(bag_m, mols, sp_q, torch.device("cpu"))
        try:
            r_single, _, _, _ = bag_serve.score_queries(
                eng, cat, scans, np.array([m_small]), ppm=15.0, topk=8
            )
            r_multi, _, _, _ = bag_serve.score_queries(
                eng,
                cat,
                scans,
                np.array([m_small]),
                ppm=15.0,
                topk=8,
                alt_masses=[[m_big]],
                alt_scans=[[alt_sc]],
            )
            assert len(r_single[0]) == 1
            assert len(r_multi[0]) == 2
        finally:
            eng.pool.shutdown(wait=True)
    finally:
        mols.close()


def test_online_calibration_separates_ppm_drift_and_signed_electron_shifts() -> None:
    masses = [200.1, 250.15, 310.2, 380.25, 450.3, 520.35, 610.4, 700.45]
    pols = [1, -1, 1, -1, 1, -1, 1, -1]
    adds = ["[M+H]+" if p > 0 else "[M-H]-" for p in pols]

    def _make_matches(prec_ppm: float, ms2_ppm: float, e_pos: float, e_neg: float):
        ms = []
        dp_diffs = []
        pm_diffs = []
        for m, pol, ad in zip(masses, pols, adds, strict=True):
            pa = parse_adduct(ad)
            assert pa is not None
            true_pmz = pa.ion_mz(m)
            e_da = e_pos if pol > 0 else e_neg
            obs_pmz = true_pmz * (1.0 + prec_ppm * 1e-6) + e_da
            frags = []
            for fmz in (85.05, 145.08, 195.12):
                frags.append((fmz * (1.0 + ms2_ppm * 1e-6) + e_da, fmz))
            ms.append((pol, obs_pmz, ad, m, frags))
            pm_diffs.append(prec_ppm - ms2_ppm)
            dp_diffs.append(e_pos - e_neg)
        return ms, dp_diffs, pm_diffs

    m_p6, dp_p6, pm_p6 = _make_matches(6.0, 0.0, 0.0, 0.0)
    cal_p6 = fit_instrument_calibration(m_p6, dp_p6, pm_p6, e_policy="auto", ppm_policy="auto")
    assert cal_p6.e_shift_pos_da == 0.0
    assert cal_p6.e_shift_neg_da == 0.0
    assert cal_p6.prec_ppm == pytest.approx(6.0, abs=0.2)
    assert cal_p6.ms2_ppm == 0.0

    m_c10, dp_c10, pm_c10 = _make_matches(10.0, 10.0, 0.0, 0.0)
    cal_c10 = fit_instrument_calibration(m_c10, dp_c10, pm_c10, e_policy="auto", ppm_policy="auto")
    assert cal_c10.e_shift_pos_da == 0.0
    assert cal_c10.e_shift_neg_da == 0.0
    assert cal_c10.prec_ppm == pytest.approx(10.0, abs=0.2)
    assert cal_c10.ms2_ppm == pytest.approx(10.0, abs=0.2)

    m_me, dp_me, pm_me = _make_matches(0.0, 0.0, -ELECTRON, 0.0)
    cal_me = fit_instrument_calibration(m_me, dp_me, pm_me, e_policy="auto", ppm_policy="auto")
    assert cal_me.e_shift_pos_da == pytest.approx(-ELECTRON, abs=1e-9)
    assert cal_me.e_shift_neg_da == 0.0
    assert cal_me.prec_ppm == 0.0

    m_neg_e, dp_neg_e, pm_neg_e = _make_matches(0.0, 0.0, 0.0, -ELECTRON)
    cal_neg_e = fit_instrument_calibration(m_neg_e, dp_neg_e, pm_neg_e, e_policy="auto", ppm_policy="auto")
    assert cal_neg_e.e_shift_pos_da == 0.0
    assert cal_neg_e.e_shift_neg_da == pytest.approx(-ELECTRON, abs=1e-9)
    assert cal_neg_e.prec_ppm == 0.0

    m_both, dp_both, pm_both = _make_matches(6.0, 6.0, ELECTRON, 0.0)
    cal_both = fit_instrument_calibration(m_both, dp_both, pm_both, e_policy="auto", ppm_policy="auto")
    assert cal_both.e_shift_pos_da == pytest.approx(ELECTRON, abs=1e-9)
    assert cal_both.prec_ppm == pytest.approx(6.0, abs=0.3)
    assert cal_both.ms2_ppm == pytest.approx(6.0, abs=0.3)

    m_pos_1p5 = []
    for m_v in (350.1, 358.2, 365.1, 372.3, 380.2, 385.1):
        true_pmz = m_v + PROTON
        obs_pmz = true_pmz * (1.0 + 1.5e-6)
        frags = [(fmz, fmz) for fmz in (95.05, 145.08, 210.12)]
        m_pos_1p5.append((1, obs_pmz, "[M+H]+", m_v, frags))
    cal_1p5 = fit_instrument_calibration(m_pos_1p5, [], [], e_policy="auto", ppm_policy="auto")
    assert cal_1p5.e_shift_pos_da == 0.0
    assert cal_1p5.prec_ppm == pytest.approx(1.5, abs=0.15)

    bad_ms2_matches = []
    for k, m_v in enumerate((250.1, 310.2, 380.2, 440.3, 510.4)):
        true_pmz = m_v + PROTON
        frags = [(fmz * (1.0 + 12e-6), fmz) for fmz in np.linspace(80.0, 220.0, 12)] if k == 0 else []
        bad_ms2_matches.append((1, true_pmz, "[M+H]+", m_v, frags))
    cal_bad_ms2 = fit_instrument_calibration(bad_ms2_matches, [], [], e_policy="auto", ppm_policy="auto")
    assert cal_bad_ms2.ms2_ppm == 0.0

    pa_form = parse_adduct("[M+CH2O2-H]-")
    assert pa_form is not None
    m_ion_form = [
        (-1, pa_form.ion_mz(m_v) * (1.0 + 10.0e-6), "[M+CH2O2-H]-", m_v, [])
        for m_v in (250.1, 310.2, 380.2, 440.3, 510.4, 590.5)
    ]
    cal_ion_form = fit_instrument_calibration(m_ion_form, [], [], e_policy="auto", ppm_policy="auto")
    assert cal_ion_form.prec_ppm == pytest.approx(10.0, abs=0.15)

    cal_noc1_sym = fit_instrument_calibration([], [2.0 * ELECTRON] * 8, [0.0] * 12, e_policy="auto", ppm_policy="auto")
    assert cal_noc1_sym.e_shift_pos_da == pytest.approx(ELECTRON, abs=1e-9)
    assert cal_noc1_sym.e_shift_neg_da == pytest.approx(-ELECTRON, abs=1e-9)
    assert cal_noc1_sym.prec_ppm == 0.0

    cal_noc1_ambig = fit_instrument_calibration([], [ELECTRON] * 8, [0.0] * 12, e_policy="auto", ppm_policy="auto")
    assert cal_noc1_ambig.e_shift_pos_da == 0.0
    assert cal_noc1_ambig.e_shift_neg_da == 0.0

    cal_noc1_p6 = fit_instrument_calibration([], [0.0] * 8, [6.0] * 14, e_policy="auto", ppm_policy="auto")
    assert cal_noc1_p6.e_shift_pos_da == 0.0
    assert cal_noc1_p6.prec_ppm == 0.0
    assert cal_noc1_p6.ms2_ppm == 0.0

    from casmi.pipeline.crossfit.serve_physics import _scan_polarity
    assert _scan_polarity("negative", "[M+H]+") == c1_gate.polarity_code("negative", "[M+H]+") == -1
    assert _scan_polarity("positive", "[M-H]-") == c1_gate.polarity_code("positive", "[M-H]-") == 1

    rng = np.random.default_rng(7)
    s1_res = np.concatenate([rng.normal(4.0, 0.6, 20), rng.uniform(-14.0, 14.0, 15)]).tolist()
    assert estimate_stage1_mode_ppm(s1_res) == pytest.approx(4.0, abs=0.6)
    clean_res = rng.normal(0.1, 0.6, 30).tolist()
    assert estimate_stage1_mode_ppm(clean_res) == 0.0

    df_raw = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": 400.0 * (1.0 + 6e-6) - ELECTRON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [100.0 * (1.0 + 4e-6) - ELECTRON, 200.0 * (1.0 + 4e-6) - ELECTRON],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    df_c = apply_calibration_to_dataframe(
        df_raw,
        ["timstof"],
        {"timstof": InstrumentCalibration(e_shift_pos_da=-ELECTRON, prec_ppm=6.0, ms2_ppm=4.0)},
    )
    assert float(df_c["precursor_mz"][0]) == pytest.approx(400.0, abs=1e-5)
    assert float(df_c["ms2_mzs"][0][0]) == pytest.approx(100.0, abs=1e-5)
    assert float(df_c["ms2_mzs"][0][1]) == pytest.approx(200.0, abs=1e-5)

    rows_sig = []
    grps_sig = []
    pa_na = parse_adduct("[M+Na]+")
    assert pa_na is not None
    for k in range(6):
        m_k = 300.1 + 15.0 * k
        pmz_p = (m_k + PROTON) * (1.0 + 6e-6) - ELECTRON
        pmz_n = (m_k - PROTON) * (1.0 + 6e-6)
        base_r = len(rows_sig)
        rows_sig.append(
            {
                "molecule_id": f"DP_{k}",
                "precursor_mz": pmz_p,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [100.0, m_k + PROTON - ELECTRON],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        )
        rows_sig.append(
            {
                "molecule_id": f"DP_{k}",
                "precursor_mz": pmz_n,
                "adduct": "[M-H]-",
                "ionization_mode": "negative",
                "ms2_mzs": [100.0, m_k - PROTON],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        )
        grps_sig.append([base_r, base_r + 1])
    base_na = len(rows_sig)
    rows_sig.append(
        {
            "molecule_id": "NA_ONLY",
            "precursor_mz": pa_na.ion_mz(340.2) + 0.002,
            "adduct": "[M+Na]+",
            "ionization_mode": "positive",
            "ms2_mzs": [100.0, pa_na.ion_mz(340.2)],
            "ms2_normalized_intensities": [0.5, 1.0],
        }
    )
    rows_sig.append(
        {
            "molecule_id": "NA_ONLY",
            "precursor_mz": 340.2 - PROTON,
            "adduct": "[M-H]-",
            "ionization_mode": "negative",
            "ms2_mzs": [100.0, 340.2 - PROTON],
            "ms2_normalized_intensities": [0.5, 1.0],
        }
    )
    grps_sig.append([base_na, base_na + 1])
    df_sig = pl.DataFrame(rows_sig)
    dp_i, pm_i, dp_a, pm_a = collect_self_calibration_signals(
        df_sig, ["timstof"] * df_sig.height, grps_sig
    )
    assert len(dp_a) == 7 and float(np.median(dp_a)) == pytest.approx(-ELECTRON, abs=2e-5)
    assert len(pm_a) == 7 and float(np.median(pm_a)) == pytest.approx(6.0, abs=0.2)
    assert "timstof" in dp_i and "timstof" in pm_i


def test_probe_calibration_matches_excludes_dimers_and_preserves_shared_cache(tmp_path: Path) -> None:
    smi = "CCCCCCCCCCCCCCCCCC"
    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smi)))
    pa_h = parse_adduct("[M+H]+")
    pa_2h = parse_adduct("[2M+H]+")
    assert pa_h is not None and pa_2h is not None
    pmz_h = pa_h.ion_mz(m0)
    pmz_2h = pa_2h.ion_mz(m0)

    lib_p = tmp_path / "lib.parquet"
    pl.DataFrame(
        [
            {
                "inchikey14": "AAAAAAAAAAAAAA",
                "normalized_smiles": smi,
                "molecular_formula": "C18H38",
                "precursor_mz": pmz_h,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "ms2_mzs": [85.05, 145.08, 210.12],
                "ms2_normalized_intensities": [0.6, 1.0, 0.8],
            }
        ]
    ).write_parquet(lib_p)
    lib = c1_gate.LibraryIndex(lib_p)
    shared_cache = c1_gate._PeakStore(lib.n)
    lib._peaks_cache = shared_cache

    df_dim = pl.DataFrame(
        [
            {
                "molecule_id": "M0",
                "precursor_mz": pmz_2h,
                "adduct": "[2M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [85.05, 145.08, 210.12],
                "ms2_normalized_intensities": [0.6, 1.0, 0.8],
            }
        ]
    )
    gm_dim, _ = cf_inf._probe_calibration_matches(df_dim, lib, ["timstof"])
    assert gm_dim == []

    df_mono = pl.DataFrame(
        [
            {
                "molecule_id": "M0",
                "precursor_mz": pmz_h,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [85.05, 145.08, 210.12],
                "ms2_normalized_intensities": [0.6, 1.0, 0.8],
            }
        ]
    )
    gm_mono, im_mono = cf_inf._probe_calibration_matches(df_mono, lib, ["timstof"])
    assert len(gm_mono) == 1 and len(im_mono["timstof"]) == 1
    assert 0 in shared_cache


def test_stage1_mode_per_instrument_repacks_without_shifting_ms2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smis = [f"{'C' * (10 + k)}O" for k in range(18)]
    ms = [float(Descriptors.ExactMolWt(Chem.MolFromSmiles(s))) for s in smis]
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_s1m"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(7, adducts)

    rows = []
    for k in range(16):
        rows.append(
            {
                "molecule_id": f"D_{k}",
                "instrument_type": "timsTOF",
                "precursor_mz": (ms[k] + PROTON) * (1.0 + 4.0e-6),
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [71.09, 85.10],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        )
    for k in range(2):
        rows.append(
            {
                "molecule_id": f"C_{k}",
                "instrument_type": "Orbitrap",
                "precursor_mz": ms[16 + k] + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [71.09, 85.10],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        )
    df_q = pl.DataFrame(rows)

    call_masses: list[np.ndarray] = []

    def _fake_sq(engine, cat_arg, scans, mass_arr, **kw):
        call_masses.append(np.asarray(mass_arr, dtype=np.float64).copy())
        n_q = len(mass_arr)
        r_l, s_l, x_l, p_l = [], [], [], []
        for idx_q in range(n_q):
            r_l.append(np.array([idx_q, (idx_q + 1) % len(smis)], dtype=np.int64))
            s_l.append(np.array([2.0, float("nan")], dtype=np.float64))
            x_l.append(np.array([0.5, 0.0], dtype=np.float64))
            p_l.append(np.array([0.0, 0.0], dtype=np.float64))
        return r_l, s_l, x_l, p_l

    monkeypatch.setattr(bag_serve, "score_queries", _fake_sq)

    assets = cf_inf.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=mols,
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        hidden_electron_shift="false",
        online_ppm_calibration="auto",
        use_c1_gate=False,
    )
    try:
        res = cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert len(call_masses) == 2
        assert len(call_masses[0]) == 18
        assert len(call_masses[1]) == 16
        cal_rep = res.report["online_calibration_by_instrument"]
        g_tims = cf_inf.instrument_domain("timsTOF")
        g_orbi = cf_inf.instrument_domain("Orbitrap")
        assert g_tims != g_orbi
        assert cal_rep[g_tims]["prec_ppm"] == pytest.approx(4.0, abs=0.25)
        assert cal_rep[g_tims]["ms2_ppm"] == 0.0
        assert cal_rep[g_orbi]["prec_ppm"] == 0.0
        assert cal_rep[g_orbi]["ms2_ppm"] == 0.0
        assert float(call_masses[1][0]) == pytest.approx(ms[0], abs=1e-4)

        call_n = 0

        def _fake_sq_deadline(engine, cat_arg, scans, mass_arr, **kw):
            nonlocal call_n
            call_n += 1
            return _fake_sq(engine, cat_arg, scans, mass_arr, **kw)

        monkeypatch.setattr(bag_serve, "score_queries", _fake_sq_deadline)
        monkeypatch.setattr(cf_inf, "deadline_exceeded", lambda margin_s=0.0: call_n >= 1)
        res_dl = cf_inf.predict_dataframe(df_q, assets, cfg, strict=False)
        assert "C_0" in res_dl.ranked_smiles and len(res_dl.ranked_smiles["C_0"]) > 0
        assert "C_1" in res_dl.ranked_smiles and len(res_dl.ranked_smiles["C_1"]) > 0
        assert res_dl.report["deadline_degraded_queries"] == 16
    finally:
        mols.close()


def test_monte_carlo_noisy_calibration_and_cross_instrument_isolation(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261214)

    def _sim_matches(n_pos: int, n_neg: int, p_pos: float, p_neg: float, e_pos: float, e_neg: float, sig_ppm: float):
        out = []
        for pol, n_p, p_t, e_t, ad in ((1, n_pos, p_pos, e_pos, "[M+H]+"), (-1, n_neg, p_neg, e_neg, "[M-H]-")):
            pa = parse_adduct(ad)
            assert pa is not None
            for mv in rng.uniform(200.0, 650.0, n_p).tolist():
                t_pmz = pa.ion_mz(mv)
                obs_pmz = t_pmz * (1.0 + (p_t + float(rng.normal(0.0, sig_ppm))) * 1e-6) + e_t
                frags = [
                    (f * (1.0 + (p_t + float(rng.normal(0.0, sig_ppm))) * 1e-6) + e_t, f)
                    for f in (85.0, 145.0, 210.0)
                ]
                out.append((pol, obs_pmz, ad, mv, frags))
        return out

    for n_p, n_n, p_p, p_n, sig, ppm_pol in (
        (4, 4, 0.0, 0.0, 3.0, "auto"),
        (5, 5, 0.0, 0.0, 3.0, "auto"),
        (8, 8, 0.0, 0.0, 3.0, "auto"),
        (16, 9, 0.0, 0.0, 3.0, "auto"),
        (16, 9, 0.0, 0.0, 3.0, "off"),
        (16, 9, 4.0, 0.0, 3.0, "auto"),
        (50, 50, 2.5, 0.0, 1.5, "auto"),
    ):
        fp = 0
        fp_ppm = 0
        for _ in range(60):
            cal = fit_instrument_calibration(
                _sim_matches(n_p, n_n, p_p, p_n, 0.0, 0.0, sig),
                [],
                [],
                e_policy="auto",
                ppm_policy=ppm_pol,
            )
            if cal.e_shift_pos_da != 0.0 or cal.e_shift_neg_da != 0.0:
                fp += 1
            if p_p == 0.0 and p_n == 0.0 and (cal.eff_prec_ppm(1) != 0.0 or cal.eff_prec_ppm(-1) != 0.0):
                fp_ppm += 1
        assert fp <= 1
        if p_p == 0.0 and p_n == 0.0:
            assert fp_ppm <= 2

    cal_33 = fit_instrument_calibration(
        _sim_matches(3, 3, 8.0, 8.0, 0.0, 0.0, 0.2),
        [],
        [],
        e_policy="auto",
        ppm_policy="auto",
    )
    assert cal_33.eff_prec_ppm(1) == pytest.approx(8.0, abs=0.5)
    assert cal_33.eff_prec_ppm(-1) == pytest.approx(8.0, abs=0.5)

    cal_asym = fit_instrument_calibration(
        _sim_matches(60, 60, 2.5, 0.0, 0.0, 0.0, 1.5),
        [],
        [],
        e_policy="auto",
        ppm_policy="auto",
    )
    assert cal_asym.e_shift_pos_da == 0.0 and cal_asym.e_shift_neg_da == 0.0
    assert cal_asym.eff_prec_ppm(1) == pytest.approx(2.5, abs=0.6)
    assert cal_asym.eff_prec_ppm(-1) == 0.0

    tp_e = 0
    for _ in range(30):
        cal_e = fit_instrument_calibration(
            _sim_matches(20, 10, 6.0, 6.0, ELECTRON, 0.0, 0.8),
            [],
            [],
            e_policy="auto",
            ppm_policy="auto",
        )
        if abs(cal_e.e_shift_pos_da - ELECTRON) < 1e-9 and cal_e.e_shift_neg_da == 0.0:
            tp_e += 1
    assert tp_e >= 27

    smis = [f"{'C' * (12 + k)}O" for k in range(8)]
    ms = [float(Descriptors.ExactMolWt(Chem.MolFromSmiles(s))) for s in smis]
    lib_rows = []
    q_rows = []
    for k, (smi, mv) in enumerate(zip(smis, ms, strict=True)):
        pmz = mv + PROTON
        frags = [55.05, 85.08, 125.12]
        its = [0.5, 1.0, 0.7]
        lib_rows.append(
            {
                "inchikey14": f"KEYISO0000000{k}",
                "normalized_smiles": smi,
                "molecular_formula": Chem.rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi)),
                "precursor_mz": pmz,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "ms2_mzs": frags,
                "ms2_normalized_intensities": its,
            }
        )
        is_tims = k < 6
        shift_k = ELECTRON if is_tims else 0.0
        q_rows.append(
            {
                "molecule_id": f"Q_{k}",
                "instrument_type": "timsTOF" if is_tims else "Orbitrap",
                "precursor_mz": pmz + shift_k,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [x + shift_k for x in frags],
                "ms2_normalized_intensities": its,
            }
        )
    lib_p = tmp_path / "iso_lib.parquet"
    pl.DataFrame(lib_rows).write_parquet(lib_p)
    lib = c1_gate.LibraryIndex(lib_p)
    df_mix = pl.DataFrame(q_rows)
    r_insts = cf_inf._row_instrument_groups(df_mix)
    cal_map, _, sh_map, _ = cf_inf._resolve_online_calibration(
        "auto", "auto", df_mix, lib, r_insts, [[i] for i in range(df_mix.height)]
    )
    g_tims = cf_inf.instrument_domain("timsTOF")
    g_orbi = cf_inf.instrument_domain("Orbitrap")
    assert sh_map[g_tims] is True
    assert sh_map[g_orbi] is False
    assert cal_map[g_orbi].is_noop()


def test_isophys_multi_hypothesis_splits_scans_by_alt_mass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smis = ["CCCCO", "CCCCCC=O"]
    m_small = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[0])))
    m_big = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[1])))
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_mh_iso"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(9, adducts)

    def _fake_sq(engine, cat_arg, scans, mass_arr, **kw):
        return (
            [np.array([0, 1], dtype=np.int64)],
            [np.array([1.0, 0.9], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64)],
        )

    monkeypatch.setattr(bag_serve, "score_queries", _fake_sq)
    iso_score_mod = __import__("casmi.models.isophys.score", fromlist=["score_raw_bags_candidates"])
    seen_calls: list[tuple[list[float], list[str]]] = []

    def _fake_iso(model, raw_bags, smis_list, device, **kw):
        out = []
        for rb, sl in zip(raw_bags, smis_list, strict=True):
            seen_calls.append(([float(s["precursor_mz"]) for s in rb], list(sl)))
            out.append({"score": np.full(len(sl), 3.0, dtype=np.float64), "valid": np.ones(len(sl), dtype=np.bool_)})
        return out

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _fake_iso)

    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m_small + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [41.04, 57.07],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q0",
                "precursor_mz": m_small + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [41.04, 57.07],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "Q0",
                "precursor_mz": m_big + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [43.05, 71.09],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
        ]
    )

    class _FakeIsoModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = type("C", (), {"eval_max_peaks": 64, "pre_denoise_abc_iso": False})()

    assets = cf_inf.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=mols,
        isophys_model=_FakeIsoModel(),
        iso_models=(_FakeIsoModel(),),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=False,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
        multi_adduct_window=True,
    )
    try:
        cf_inf.predict_dataframe(df_q, assets, cfg, strict=True)
        assert len(seen_calls) == 2
        by_smi = {sl[0]: pmzs for pmzs, sl in seen_calls}
        assert len(by_smi[smis[0]]) == 2 and all(abs(p - (m_small + PROTON)) < 1e-4 for p in by_smi[smis[0]])
        assert len(by_smi[smis[1]]) == 1 and abs(by_smi[smis[1]][0] - (m_big + PROTON)) < 1e-4
    finally:
        mols.close()


def test_ion_space_adduct_iso_loglik_and_isophys_m2_preservation() -> None:
    adducts = ["[M+H]+", "[M+Cl]-", "[M+K]+", "[M+C2H4O2-H]-", "[2M+Na]+"]
    m_c18 = 300.15
    pa_cl = parse_adduct("[M+Cl]-")
    pa_h = parse_adduct("[M+H]+")
    pa_ac = parse_adduct("[M+C2H4O2-H]-")
    assert pa_cl is not None and pa_h is not None and pa_ac is not None
    pmz_cl = pa_cl.ion_mz(m_c18)
    df_cl = pl.DataFrame(
        [
            {
                "molecule_id": "M_CL",
                "precursor_mz": pmz_cl,
                "adduct": "[M+Cl]-",
                "ionization_mode": "negative",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [100.0, pmz_cl, pmz_cl + bag_sp.C13, pmz_cl + 1.9970, pmz_cl + bag_sp.C13_2],
                "ms2_normalized_intensities": [0.5, 1.0, 0.20, 0.32, 0.02],
            }
        ]
    )
    sp_cl, neu_cl = cf_inf._pack_bag_scans(df_cl, adducts, max_peaks=96, above_precursor_da=2.5)
    ok_arr, dlt_arr = bag_sp._adduct_iso_params(sp_cl)
    assert bool(ok_arr[0]) and bool(ok_arr[1]) and bool(ok_arr[2]) and bool(ok_arr[3])
    assert not bool(ok_arr[4])
    assert float(dlt_arr[1, 3]) == pytest.approx(0.32, abs=0.01)

    us = bag_sp.UnitShape(1, 1, 128, cross_peaks=16)
    v = {k: np.zeros(s, d) for k, (d, s) in us.fields().items()}
    sc = np.full((1, bag_sp.MAX_SCANS), -1, np.int32)
    sc[0, 0] = 0
    bag_sp.units(sp_cl, us, v, sc, neu_cl, True, 128, raw_iso=True, raw_iso_m2=True)
    assert bool(v["sc_iso_ok"][0])
    assert float(v["sc_iso_delta"][0, 3]) == pytest.approx(0.32, abs=0.01)

    mcfg = BagConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_mult=2, d_embed=16, dropout=0.0, use_ret=False,
        n_fourier=8, n_adducts=len(adducts), mol_hidden=32, graph_d=32, graph_layers=1, graph_heads=2,
        cross_layers=0, bits=False, formula=True, iso_physics=True, raw_iso=True, raw_iso_m2=True,
    )
    bm = BagModel(mcfg).eval()
    vt = {k: torch.from_numpy(val) for k, val in v.items()}
    obs_iso = bm._bag_obs_iso(vt, 1)
    assert obs_iso.shape == (1, 9)

    f_no_cl = torch.zeros((1, 2, 16), dtype=torch.float32)
    f_no_cl[0, 0, [0, 1, 3]] = torch.tensor([18.0, 20.0, 3.0])
    f_no_cl[0, 1, [0, 1, 3, 5]] = torch.tensor([18.0, 20.0, 3.0, 1.0])
    ll = bm.iso_loglik(obs_iso[:, None], f_no_cl)[0]
    assert float(ll[0]) >= float(ll[1])

    pmz_h = pa_h.ion_mz(m_c18)
    pmz_ac = pa_ac.ion_mz(m_c18)
    df_mix_iso = pl.DataFrame(
        [
            {
                "molecule_id": "M_MIX_ISO",
                "precursor_mz": pmz_h,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [100.0, pmz_h, pmz_h + bag_sp.C13],
                "ms2_normalized_intensities": [0.5, 1.0, 0.20],
            },
            {
                "molecule_id": "M_MIX_ISO",
                "precursor_mz": pmz_ac,
                "adduct": "[M+C2H4O2-H]-",
                "ionization_mode": "negative",
                "collision_energy_ev": 20.0,
                "ms2_mzs": [100.0, pmz_ac, pmz_ac + bag_sp.C13, pmz_ac + bag_sp.C13_2],
                "ms2_normalized_intensities": [0.5, 1.0, 0.22, 0.03],
            },
        ]
    )
    sp_mi, _ = cf_inf._pack_bag_scans(df_mix_iso, adducts, max_peaks=96, above_precursor_da=2.5)
    us2 = bag_sp.UnitShape(1, 2, 128, cross_peaks=16)
    v2 = {k: np.zeros(s, d) for k, (d, s) in us2.fields().items()}
    sc2 = np.full((1, bag_sp.MAX_SCANS), -1, np.int32)
    sc2[0, 0] = 0
    sc2[0, 1] = 1
    bag_sp.units(sp_mi, us2, v2, sc2, np.array([m_c18]), True, 128, raw_iso=True, raw_iso_m2=True)
    obs_mix = bm._bag_obs_iso({k: torch.from_numpy(val) for k, val in v2.items()}, 1)
    assert obs_mix.shape == (1, 9) and float(obs_mix[0, 4]) > 0.0

    sd = extract_bag_from_raw_scans(
        [
            {
                "mz": np.array([100.0, pmz_cl, pmz_cl + bag_sp.C13, pmz_cl + bag_sp.C13_2]),
                "intensity": np.array([0.5, 1.0, 0.20, 0.03], dtype=np.float32),
                "precursor_mz": pmz_cl,
                "adduct": "[M+Cl]-",
                "ce": [20.0],
            }
        ],
        DEFAULT_ADDUCTS,
        max_peaks=128,
    )
    assert np.any(np.isclose(sd["mzs"][0], pmz_cl + bag_sp.C13_2, atol=1e-4))


def test_writer_logp_and_count_plumbed_to_c3_bayesian_and_oof(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smis = ["CCCCO", "CC(C)CO"]
    m0 = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(smis[0])))
    adducts = ["[M+H]+", "[M-H]-"]
    static_root = tmp_path / "static_wr"
    store_d, cat_d = _build_full_bag_static(static_root, smis)
    cat = catalogue.Catalogue(store=store_d, directory=cat_d, fp_path=store_d / "fp.npy")
    store_smi, ext_smi = _load_smiles_lookup(store_d, cat)
    mols = bag_serve.ShardMolecules(cat, store_d / "db_row.npy", static_root / "inverse_shards")
    bag_m, _ = _make_tiny_bag_model(5, adducts)

    def _fake_sq(engine, cat_arg, scans, mass, **kw):
        return (
            [np.array([0, 1], dtype=np.int64)],
            [np.array([1.0, 0.5], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64)],
            [np.array([0.0, 0.0], dtype=np.float64)],
        )

    monkeypatch.setattr(bag_serve, "score_queries", _fake_sq)
    seen_kw: dict[str, object] = {}
    orig_il = c3_gate.interleave_c3_bayesian_probs

    def _spy_il(*args, **kwargs):
        seen_kw["gen_writer_logp"] = kwargs.get("gen_writer_logp")
        seen_kw["gen_writer_count"] = kwargs.get("gen_writer_count")
        return orig_il(*args, **kwargs)

    monkeypatch.setattr(c3_gate, "interleave_c3_bayesian_probs", _spy_il)

    class _FakeC3:
        def generate_and_score(self, mids, q_scans, q_mass, **kw):
            return (
                {
                    "Q0": [
                        {
                            "smiles": "CCC(C)O",
                            "key": str(metric_key("CCC(C)O")),
                            "s1": 1.0,
                            "cross": 0.0,
                            "iso": 1.0,
                            "an": 0.0,
                            "pms3": 0.0,
                            "prior": 0.0,
                            "writer_logp": -2.5,
                            "writer_count": 7,
                        },
                        {
                            "smiles": "CCOCC",
                            "key": str(metric_key("CCOCC")),
                            "s1": 1.0,
                            "cross": 0.0,
                            "iso": 1.0,
                            "an": 0.0,
                            "pms3": 0.0,
                            "prior": 0.0,
                            "writer_logp": -8.0,
                            "writer_count": 1,
                        },
                    ]
                },
                {"n_queries": 1},
            )

    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q0",
                "precursor_mz": m0 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [41.04, 57.07],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    assets = cf_inf.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=bag_m,
        bag_models=(bag_m,),
        bag_adduct_names=adducts,
        bag_mols=mols,
        c3_online_engine=_FakeC3(),
        c3_bayesian_params=c3_gate.BayesianInterleaveParams(
            w_writer_logp_rank=2.0,
            w_writer_count_rank=0.5,
        ),
    )
    cfg = PipelineConfig(
        stage1_kind="bag",
        c3_mode="online",
        c3_interleave="bayesian",
        c3_max_inject=4,
        hidden_electron_shift="false",
        online_ppm_calibration="off",
    )
    try:
        res = cf_inf.predict_dataframe(df_q, assets, cfg, strict=True, return_c3_oof=True)
        assert seen_kw["gen_writer_logp"] is not None
        assert seen_kw["gen_writer_count"] is not None
        assert np.allclose(seen_kw["gen_writer_logp"], [-2.5, -8.0])
        assert np.allclose(seen_kw["gen_writer_count"], [7.0, 1.0])
        assert res.c3_oof_rows is not None and len(res.c3_oof_rows) == 1
        assert "writer_logp" in str(res.c3_oof_rows[0]["gen_cands"])
        assert "writer_count" in str(res.c3_oof_rows[0]["gen_cands"])
    finally:
        mols.close()
