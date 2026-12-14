from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.core.chem import ELECTRON, PROTON
from casmi.models.isophys import data as iso_data
from casmi.models.isophys import score as iso_score
from casmi.pipeline.crossfit import inference, serve_physics
from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig
from tests.pipeline.test_serve_eval_parity import _build_synthetic_static, _write_tiny_scorer


def test_isophys_abc_iso_prioritizes_denoised_without_skew(tmp_path: Path, monkeypatch) -> None:
    cfg_raw = SimpleNamespace(eval_max_peaks=128, pre_denoise_abc_iso=False, denoise_mode="raw")
    cfg_abc = SimpleNamespace(eval_max_peaks=128, pre_denoise_abc_iso=False, denoise_mode="abc_iso")
    cfg_pre = SimpleNamespace(eval_max_peaks=128, pre_denoise_abc_iso=True, denoise_mode="abc_iso")

    assert not iso_score._prioritize_denoise_abc_iso(cfg_raw)
    assert iso_score._prioritize_denoise_abc_iso(cfg_abc)
    assert not iso_score._prioritize_denoise_abc_iso(cfg_pre)

    assert not inference._iso_needs_unclipped_peaks(SimpleNamespace(cfg=cfg_raw))
    assert inference._iso_needs_unclipped_peaks(SimpleNamespace(cfg=cfg_abc))
    assert inference._iso_needs_unclipped_peaks(SimpleNamespace(cfg=cfg_pre))

    pmz = 320.15
    noise_mzs = np.linspace(100.45, 220.45, 40, dtype=np.float64)
    real_mzs = np.linspace(100.05, 220.05, 50, dtype=np.float64)
    small_scan = [
        {
            "mz": np.concatenate([noise_mzs, real_mzs]),
            "intensity": np.concatenate([np.linspace(0.6, 1.0, 40), np.linspace(0.05, 0.3, 50)]),
            "precursor_mz": pmz,
            "adduct": "[M+H]+",
            "ce": [20.0],
        }
    ]
    bag_base = iso_data.extract_bag_from_raw_scans(
        small_scan, ("[M+H]+",), max_peaks=128, pre_denoise_abc_iso=False, prioritize_denoise_abc_iso=False
    )
    bag_prio = iso_data.extract_bag_from_raw_scans(
        small_scan, ("[M+H]+",), max_peaks=128, pre_denoise_abc_iso=False, prioritize_denoise_abc_iso=True
    )
    assert np.array_equal(bag_base["mzs"][0], bag_prio["mzs"][0])
    assert np.array_equal(bag_base["ws"][0], bag_prio["ws"][0])
    assert np.array_equal(bag_base["feats"][0], bag_prio["feats"][0])
    assert np.array_equal(bag_base["eff_w"], bag_prio["eff_w"])

    dense_noise = np.arange(80, 220, dtype=np.float64) + 0.50
    dense_real = np.arange(80, 170, dtype=np.float64) + 0.04
    dense_scan = [
        {
            "mz": np.concatenate([dense_noise, dense_real]),
            "intensity": np.concatenate([np.linspace(0.6, 1.0, len(dense_noise)), np.linspace(0.05, 0.25, len(dense_real))]),
            "precursor_mz": pmz,
            "adduct": "[M+H]+",
            "ce": [20.0],
        }
    ]
    bag_dense_prio = iso_data.extract_bag_from_raw_scans(
        dense_scan, ("[M+H]+",), max_peaks=128, pre_denoise_abc_iso=False, prioritize_denoise_abc_iso=True
    )
    assert len(bag_dense_prio["mzs"][0]) == 128
    for r_mz in dense_real:
        assert np.any(np.isclose(bag_dense_prio["mzs"][0], r_mz, atol=1e-6))

    very_dense_real = np.arange(60, 210, dtype=np.float64) + 0.03
    very_dense_scan = [
        {
            "mz": np.concatenate([dense_noise, very_dense_real]),
            "intensity": np.concatenate([np.linspace(0.6, 1.0, len(dense_noise)), np.linspace(0.05, 0.40, len(very_dense_real))]),
            "precursor_mz": pmz,
            "adduct": "[M+H]+",
            "ce": [20.0],
        }
    ]
    bag_all_real = iso_data.extract_bag_from_raw_scans(
        very_dense_scan, ("[M+H]+",), max_peaks=128, pre_denoise_abc_iso=False, prioritize_denoise_abc_iso=True
    )
    assert len(bag_all_real["mzs"][0]) == 128
    assert not np.any(np.isin(np.round(bag_all_real["mzs"][0], 4), np.round(dense_noise, 4)))

    static = tmp_path / "static"
    _build_synthetic_static(static)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    cfg_load = PipelineConfig(stage1_kind="crossfit", use_isophys=False, max_peaks=128, hidden_electron_shift="false")
    cfg_load.save(bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    assets_base = inference.InferenceAssets.load(bundle, static, cfg_load, device_name="cpu", strict=True)
    cfg_iso = PipelineConfig(stage1_kind="crossfit", use_isophys=True, max_peaks=128, hidden_electron_shift="false")

    seen_lens: list[int] = []

    def _spy_single(model, raw_bags, smis_list, device, **kw):
        seen_lens.append(len(raw_bags[0][0]["mz"]))
        return [{"score": np.zeros(len(sl), dtype=np.float32)} for sl in smis_list]

    monkeypatch.setattr(iso_score, "score_raw_bags_candidates", _spy_single)

    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q_ABC",
                "precursor_mz": 46.041865 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": np.concatenate(
                    [
                        np.linspace(10.45, 35.45, 100, dtype=np.float64),
                        np.linspace(12.01, 45.01, 120, dtype=np.float64),
                    ]
                ).tolist(),
                "ms2_normalized_intensities": np.concatenate(
                    [np.linspace(0.5, 1.0, 100), np.linspace(0.05, 0.3, 120)]
                ).tolist(),
            }
        ]
    )

    m_abc = SimpleNamespace(cfg=cfg_abc)
    assets_abc = inference.InferenceAssets(
        device=assets_base.device,
        stage1_kind=assets_base.stage1_kind,
        cat=assets_base.cat,
        store_smi=assets_base.store_smi,
        ext_smi=assets_base.ext_smi,
        crossfit_model=assets_base.crossfit_model,
        crossfit_prior=assets_base.crossfit_prior,
        adduct_vocab=assets_base.adduct_vocab,
        isophys_model=m_abc,
        iso_models=(m_abc,),
    )
    inference.predict_dataframe(df_q, assets_abc, cfg_iso, strict=True)
    assert seen_lens[-1] == 220


def test_clean_ms2_peaks_real_iso_windows_ringing_drop_and_z2_safety() -> None:
    pmz = 320.1500
    frag_mzs = np.linspace(60.0, 290.0, 120)
    frag_its = np.linspace(0.20, 0.80, 120)
    ring_mzs = np.concatenate([np.linspace(pmz - 0.50, pmz - 0.08, 20), np.linspace(pmz + 0.08, pmz + 0.50, 20)])
    ring_its = np.full(len(ring_mzs), 1.0)
    junk_above_mzs = np.array([pmz + 0.70, pmz + 0.85, pmz + 1.30, pmz + 1.60, pmz + 2.30])
    junk_above_its = np.full(len(junk_above_mzs), 0.10)
    iso_mzs = np.array([pmz + 0.001, pmz + 1.0034, pmz + 2.0050])
    iso_its = np.array([0.04, 0.015, 0.005])

    all_mzs = np.concatenate([frag_mzs, ring_mzs, junk_above_mzs, iso_mzs])
    all_its = np.concatenate([frag_its, ring_its, junk_above_its, iso_its])

    cmz, _cit = inference.clean_ms2_peaks(all_mzs, all_its, pmz, max_peaks=96, above_precursor_da=2.5, charge=1)
    assert len(cmz) == 96
    dm = np.abs(cmz - pmz)
    assert not np.any((dm > 0.05) & (dm < 0.55))
    for target in iso_mzs:
        assert np.any(np.isclose(cmz, target, atol=1e-6))
    for junk in junk_above_mzs:
        assert not np.any(np.isclose(cmz, junk, atol=1e-6))
    assert int(np.count_nonzero(cmz < pmz - 0.55)) == 93

    z2_m1 = pmz + 0.5017
    z2_mzs = np.concatenate([frag_mzs, np.array([pmz, z2_m1, pmz + 1.0034])])
    z2_its = np.concatenate([frag_its, np.array([0.04, 0.02, 0.01])])
    cmz_z2, _ = inference.clean_ms2_peaks(z2_mzs, z2_its, pmz, max_peaks=96, above_precursor_da=2.5, charge=2)
    assert np.any(np.isclose(cmz_z2, z2_m1, atol=1e-6))

    cmz_unclipped, _ = inference.clean_ms2_peaks(all_mzs, all_its, pmz, max_peaks=None, above_precursor_da=2.5)
    assert len(cmz_unclipped) == len(all_mzs)

    only_ring_mz, _ = inference.clean_ms2_peaks(ring_mzs[:4], ring_its[:4], pmz, max_peaks=96)
    assert len(only_ring_mz) == 4


def test_dedup_bag_rich_peaks_separates_polarity_and_adduct_and_weights_pmz() -> None:
    mz_ref = np.array([150.050, 150.052, 150.051, 150.050], dtype=np.float32)
    pmz_ref = np.array([300.0, 310.0, 298.0, 322.0], dtype=np.float32)
    nl_ref = np.array([150.0, 160.0, 148.0, 172.0], dtype=np.float32)
    ce_ref = np.array([20.0, 40.0, 40.0, 20.0], dtype=np.float32)
    pw_ref = np.array([0.2, 0.8, 0.7, 0.5], dtype=np.float32)
    prec_ref = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    valid_ref = np.array([True, True, True, True], dtype=np.bool_)
    charge_ref = np.array([1, 1, -1, 1], dtype=np.int64)
    add_ref = np.array([0, 0, 1, 2], dtype=np.int64)

    obs_cand = np.zeros((2, 4, 3), dtype=np.float32)
    obs_cand[0, 0] = [1.0, 0.0, 0.0]
    obs_cand[0, 1] = [2.0, 0.0, 0.0]
    obs_cand[0, 2] = [0.0, 5.0, 0.0]
    obs_cand[0, 3] = [0.0, 0.0, 7.0]

    pk_bag, pk_cand = iso_score._dedup_bag_rich_peaks(
        mz_ref,
        pmz_ref,
        nl_ref,
        ce_ref,
        pw_ref,
        prec_ref,
        valid_ref,
        obs_cand,
        max_peaks=16,
        tol_da=0.01,
        charge_ref=charge_ref,
        add_ref=add_ref,
    )
    assert pk_bag.shape == (3, 7)
    assert pk_cand.shape == (2, 3, 3)

    assert pk_cand[0, 0, 0] == pytest.approx(1.8, abs=1e-2)
    assert pk_cand[0, 0, 1] == pytest.approx(0.0, abs=1e-3)
    assert pk_cand[0, 0, 2] == pytest.approx(0.0, abs=1e-3)
    expected_pmz = 0.2 * 300.0 + 0.8 * 310.0
    expected_mz = 0.2 * 150.050 + 0.8 * 150.052
    assert float(pk_bag[0, 2]) == pytest.approx(expected_mz / expected_pmz, abs=1e-3)

    assert pk_cand[0, 1, 1] == pytest.approx(5.0, abs=1e-2)
    assert pk_cand[0, 1, 0] == pytest.approx(0.0, abs=1e-3)
    assert pk_cand[0, 2, 2] == pytest.approx(7.0, abs=1e-2)
    assert pk_cand[0, 2, 0] == pytest.approx(0.0, abs=1e-3)


def test_select_bag_scans_drops_redundant_merged_ce_below_max_scans() -> None:
    df_red = pl.DataFrame(
        [
            {"molecule_id": "M1", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [20.0, 40.0, 60.0], "ms2_mzs": [80.0, 90.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M1", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [20.0], "ms2_mzs": [80.0], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "M1", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [40.0], "ms2_mzs": [85.0], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "M1", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [60.0], "ms2_mzs": [90.0], "ms2_normalized_intensities": [1.0]},
        ]
    )
    assert inference._select_bag_scans(df_red, [0, 1, 2, 3], max_scans=7) == [1, 2, 3]
    assert inference._select_bag_scans(df_red, [0, 1, 2], max_scans=7) == [0, 1, 2]
    assert inference._select_bag_scans(df_red, [0], max_scans=7) == [0]

    df_cross_add = pl.DataFrame(
        [
            {"molecule_id": "M2", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": [20.0, 40.0], "ms2_mzs": [80.0], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "M2", "adduct": "[M+Na]+", "ionization_mode": "positive", "collision_energy_ev": [20.0], "ms2_mzs": [80.0], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "M2", "adduct": "[M+Na]+", "ionization_mode": "positive", "collision_energy_ev": [40.0], "ms2_mzs": [85.0], "ms2_normalized_intensities": [1.0]},
        ]
    )
    assert inference._select_bag_scans(df_cross_add, [0, 1, 2], max_scans=7) == [0, 1, 2]


def test_collect_self_calibration_signals_monomer_z1_and_guards() -> None:
    nm1 = 310.1200
    nm2 = 340.1500
    nm3 = 360.1800
    nm4 = 380.2000
    nm5 = 400.2200
    rows = [
        {"molecule_id": "A", "instrument_type": "timsTOF", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": serve_physics.ion_mz_from_neutral(nm1, "[M+H]+", 1) + ELECTRON, "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "A", "instrument_type": "timsTOF", "adduct": "[M+CH2O2-H]-", "ionization_mode": "negative", "precursor_mz": serve_physics.ion_mz_from_neutral(nm1, "[M+CH2O2-H]-", -1), "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "B", "instrument_type": "timsTOF", "adduct": "[M+Na]+", "ionization_mode": "positive", "precursor_mz": serve_physics.ion_mz_from_neutral(nm2, "[M+Na]+", 1) + ELECTRON, "ms2_mzs": [120.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "B", "instrument_type": "timsTOF", "adduct": "[M-H]-", "ionization_mode": "negative", "precursor_mz": serve_physics.ion_mz_from_neutral(nm2, "[M-H]-", -1), "ms2_mzs": [120.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "C_DIMER", "instrument_type": "timsTOF", "adduct": "[2M+H]+", "ionization_mode": "positive", "precursor_mz": serve_physics.ion_mz_from_neutral(nm3, "[2M+H]+", 1) + 0.003, "ms2_mzs": [130.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "C_DIMER", "instrument_type": "timsTOF", "adduct": "[M-H]-", "ionization_mode": "negative", "precursor_mz": serve_physics.ion_mz_from_neutral(nm3, "[M-H]-", -1), "ms2_mzs": [130.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "D_Z2", "instrument_type": "timsTOF", "adduct": "[M+2H]2+", "ionization_mode": "positive", "precursor_mz": serve_physics.ion_mz_from_neutral(nm4, "[M+2H]2+", 1) + ELECTRON, "ms2_mzs": [140.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "D_Z2", "instrument_type": "timsTOF", "adduct": "[M-H]-", "ionization_mode": "negative", "precursor_mz": serve_physics.ion_mz_from_neutral(nm4, "[M-H]-", -1), "ms2_mzs": [140.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "E_MISMATCH", "instrument_type": "timsTOF", "adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": serve_physics.ion_mz_from_neutral(nm5, "[M+H]+", 1) + 0.002, "ms2_mzs": [150.0], "ms2_normalized_intensities": [1.0]},
        {"molecule_id": "E_MISMATCH", "instrument_type": "timsTOF", "adduct": "[M+H]+", "ionization_mode": "negative", "precursor_mz": serve_physics.ion_mz_from_neutral(nm5, "[M+H]+", 1), "ms2_mzs": [150.0], "ms2_normalized_intensities": [1.0]},
    ]
    df = pl.DataFrame(rows)
    dp_by_inst, _pm_by_inst, dp_all, _pm_all = serve_physics.collect_self_calibration_signals(
        df, ["tims"] * df.height, [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    )
    assert len(dp_all) == 2
    assert sum(len(v) for v in dp_by_inst.values()) == 2
    assert np.median(dp_all) == pytest.approx(ELECTRON, abs=1e-6)
