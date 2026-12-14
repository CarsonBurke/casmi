from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import ELEMENT_MASSES, PROTON
from casmi.pipeline.crossfit import analog_engine as ae
from casmi.pipeline.crossfit import analog_score as asc


def _ref_formula_consistency(
    forms_cand: np.ndarray,
    forms_ref: np.ndarray,
    expected_delta_mass: np.ndarray | None = None,
) -> np.ndarray:
    if len(forms_cand) == 0 or len(forms_ref) == 0:
        return np.zeros((len(forms_cand), len(forms_ref)), dtype=np.float32)
    cand_ok = forms_cand.sum(axis=1) > 0
    ref_ok = forms_ref.sum(axis=1) > 0
    both_ok = cand_ok[:, None] & ref_ok[None, :]
    diff = forms_cand[:, None, :] - forms_ref[None, :, :]
    l1 = np.abs(diff).sum(axis=2).astype(np.float32)
    same_het = (diff[:, :, 2] == 0) & np.all(diff[:, :, 4:] == 0, axis=2)
    is_exact_edit = np.zeros(l1.shape, dtype=np.bool_)
    for d in asc.EDIT_FORMULA_DELTAS:
        is_exact_edit |= np.all(diff == d[None, None, :], axis=2)
    if expected_delta_mass is not None and len(expected_delta_mass) == len(forms_ref):
        exp_dm = np.asarray(expected_delta_mass, dtype=np.float64)[None, :]
        has_dm = np.isfinite(exp_dm)
        cand_m = np.tensordot(forms_cand.astype(np.float64), ELEMENT_MASSES, axes=([1], [0]))[:, None]
        ref_m = np.tensordot(forms_ref.astype(np.float64), ELEMENT_MASSES, axes=([1], [0]))[None, :]
        dm_cand = cand_m - ref_m
        ref_scale = np.maximum(np.maximum(cand_m, ref_m), np.maximum(np.abs(np.where(has_dm, exp_dm, 0.0)), 200.0))
        tol = np.maximum(0.025, 25e-6 * ref_scale)
        raw_diff = dm_cand - np.where(has_dm, exp_dm, 0.0)
        diff_m = np.abs(raw_diff)
        z = np.maximum(0.0, diff_m - tol) / tol
        mw0 = np.where(diff_m <= tol, 1.0, np.exp(-0.5 * z * z))
        diff_pm = np.minimum(np.abs(raw_diff - 1.007276466621), np.abs(raw_diff + 1.007276466621))
        zp = np.maximum(0.0, diff_pm - tol) / tol
        mw_pm = 0.95 * np.where(diff_pm <= tol, 1.0, np.exp(-0.5 * zp * zp))
        mass_w = np.where(has_dm, np.maximum(mw0, mw_pm), 1.0)
        good_v = np.where(
            l1 == 0,
            1.0,
            np.where(
                is_exact_edit,
                0.95,
                np.where(
                    same_het,
                    np.exp(-l1 / 20.0) * 0.82,
                    np.exp(-l1 / 14.0) * 0.65,
                ),
            ),
        )
        bad_v = np.exp(-l1 / 10.0) * 0.25
        score = np.where(~both_ok, 0.0, bad_v + mass_w * (good_v - bad_v))
        return score.astype(np.float32)
    score = np.where(
        ~both_ok,
        0.0,
        np.where(
            l1 == 0,
            1.0,
            np.where(
                is_exact_edit,
                0.92,
                np.where(same_het, np.exp(-l1 / 18.0) * 0.72, np.exp(-l1 / 10.0) * 0.35),
            ),
        ),
    )
    return score.astype(np.float32)


def _ik14(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    return Chem.MolToInchiKey(mol)[:14]


def _exact_mass(smi: str) -> float:
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    return float(Descriptors.ExactMolWt(mol))


def test_fluke_suppression_vs_12_peak_true_analog_and_hybrid_tol(tmp_path: Path) -> None:
    shift = 14.01565
    q_mzs = np.array(
        [
            85.028,
            100.050,
            115.075,
            130.090,
            145.105,
            160.120,
            175.135 + shift,
            190.150 + shift,
            205.165 + shift,
            220.180 + shift,
            235.195 + shift,
            250.210 + shift,
        ],
        dtype=np.float32,
    )
    q_ins = np.array(
        [0.08, 1.00, 0.14, 0.12, 0.11, 0.10, 0.14, 0.13, 0.12, 0.11, 0.10, 0.09],
        dtype=np.float32,
    )
    q_pmz = 320.20 + shift

    fluke_smi = "CCCCCCCCCC(=O)O"
    true_smi = "c1ccc2cc(O)ccc2c1"
    fluke_ik = _ik14(fluke_smi)
    true_ik = _ik14(true_smi)

    fluke_mzs = np.array([100.050, 295.444], dtype=np.float32)
    fluke_ins = np.array([1.00, 0.01], dtype=np.float32)

    true_mzs = np.array(
        [
            85.028,
            100.050,
            115.075,
            130.090,
            145.105,
            160.120,
            175.135,
            190.150,
            205.165,
            220.180,
            235.195,
            250.210,
        ],
        dtype=np.float32,
    )
    true_ins = np.array(
        [0.10, 0.45, 0.20, 0.18, 0.16, 0.15, 0.20, 0.18, 0.16, 0.15, 0.14, 0.13],
        dtype=np.float32,
    )

    train_p = tmp_path / "train.parquet"
    pl.DataFrame(
        [
            {
                "inchikey14": fluke_ik,
                "normalized_smiles": fluke_smi,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Orbitrap",
                "precursor_mz": 320.20,
                "collision_energy_ev": 20.0,
                "num_peaks": len(fluke_mzs),
                "ms2_mzs": fluke_mzs.tolist(),
                "ms2_normalized_intensities": fluke_ins.tolist(),
            },
            {
                "inchikey14": true_ik,
                "normalized_smiles": true_smi,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Orbitrap",
                "precursor_mz": 320.20,
                "collision_energy_ev": 20.0,
                "num_peaks": len(true_mzs),
                "ms2_mzs": true_mzs.tolist(),
                "ms2_normalized_intensities": true_ins.tolist(),
            },
        ]
    ).write_parquet(train_p)

    idx = ae.AnalogIndex(train_p, device="cpu", use_own_map=False)
    q_df = pl.DataFrame(
        [
            {
                "molecule_id": "Q1",
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": q_pmz,
                "ms2_mzs": q_mzs.tolist(),
                "ms2_normalized_intensities": q_ins.tolist(),
            }
        ]
    )
    hits = idx.search_batch(q_df, np.zeros(0, dtype=np.int64), hidden_electron_shift=False)
    assert len(hits) == 2
    assert hits[0]["ref_key"] == true_ik
    assert hits[1]["ref_key"] == fluke_ik
    assert hits[0]["n_unshifted"] + hits[0]["n_shifted"] == 12
    assert hits[1]["n_unshifted"] + hits[1]["n_shifted"] == 1
    assert hits[0]["sim_joint"] > hits[1]["sim_joint"]
    assert hits[1]["sim_joint"] == pytest.approx(hits[1]["sim_joint_raw"] * (1.0 / (1.0 + ae.PK_SHRINK_K)), rel=1e-5)

    m_lo1 = np.array([100.0], dtype=np.float32)
    m_lo2 = np.array([100.008], dtype=np.float32)
    w1 = np.array([1.0], dtype=np.float32)
    sj_lo, _, _, nu_lo, _ = ae.modified_entropy_pair(m_lo1, w1, m_lo2, w1, 0.0, ae.TOL)
    assert sj_lo == 0.0 and nu_lo == 0

    m_hi1 = np.array([1000.0], dtype=np.float32)
    m_hi2 = np.array([1000.009], dtype=np.float32)
    sj_hi, _, _, nu_hi, _ = ae.modified_entropy_pair(m_hi1, w1, m_hi2, w1, 0.0, ae.TOL)
    assert sj_hi == pytest.approx(1.0, abs=1e-6) and nu_hi == 1

    t_m2 = np.array([[0.8, 0.8]], dtype=np.float32)
    t_multi = np.array([[0.8, 0.8]], dtype=np.float32)
    f_cons = np.array([[0.9, 0.9]], dtype=np.float32)
    res_fluke = asc.neighbor_propagation_scores(
        t_m2[:, :1],
        t_multi[:, :1],
        f_cons[:, :1],
        ["C1"],
        ["R_FLUKE"],
        np.array([0.95], dtype=np.float32),
        np.array([0.95], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([False], dtype=np.bool_),
        np.array([1], dtype=np.int32),
    )
    res_true = asc.neighbor_propagation_scores(
        t_m2[:, 1:],
        t_multi[:, 1:],
        f_cons[:, 1:],
        ["C1"],
        ["R_TRUE"],
        np.array([0.60], dtype=np.float32),
        np.array([0.30], dtype=np.float32),
        np.array([0.30], dtype=np.float32),
        np.array([6], dtype=np.int32),
        np.array([6], dtype=np.int32),
        np.array([False], dtype=np.bool_),
        np.array([1], dtype=np.int32),
    )
    assert res_true["joint_chem"][0] > res_fluke["joint_chem"][0] * 2.0

    res_plaus_t = asc.neighbor_propagation_scores(
        t_m2[:, :1],
        t_multi[:, :1],
        f_cons[:, :1],
        ["C1"],
        ["R1"],
        np.array([0.7], dtype=np.float32),
        np.array([0.7], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([10], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([True], dtype=np.bool_),
        np.array([1], dtype=np.int32),
    )
    res_plaus_f = asc.neighbor_propagation_scores(
        t_m2[:, :1],
        t_multi[:, :1],
        f_cons[:, :1],
        ["C1"],
        ["R1"],
        np.array([0.7], dtype=np.float32),
        np.array([0.7], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([10], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([False], dtype=np.bool_),
        np.array([1], dtype=np.int32),
    )
    assert res_plaus_t["joint_chem"][0] / res_plaus_f["joint_chem"][0] == pytest.approx(1.08, rel=1e-5)


def test_dimer_exclusion_clean_rep_selection_and_300da_window(tmp_path: Path) -> None:
    dimer_only_smi = "Cc1ccccc1O"
    multi_smi = "CC(=O)Oc1ccccc1C(=O)O"
    far_smi = "COc1ccc(CC(=O)O)cc1"
    dimer_ik = _ik14(dimer_only_smi)
    multi_ik = _ik14(multi_smi)
    far_ik = _ik14(far_smi)

    rows = [
        {
            "inchikey14": dimer_ik,
            "normalized_smiles": dimer_only_smi,
            "adduct": "[2M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": 2.0 * _exact_mass(dimer_only_smi) + PROTON,
            "collision_energy_ev": 20.0,
            "num_peaks": 20,
            "ms2_mzs": np.linspace(50.0, 200.0, 20).tolist(),
            "ms2_normalized_intensities": np.linspace(0.1, 1.0, 20).tolist(),
        },
        {
            "inchikey14": dimer_ik,
            "normalized_smiles": dimer_only_smi,
            "adduct": "[2M-H]-",
            "ionization_mode": "negative",
            "instrument_type": "Orbitrap",
            "precursor_mz": 2.0 * _exact_mass(dimer_only_smi) - PROTON,
            "collision_energy_ev": 20.0,
            "num_peaks": 20,
            "ms2_mzs": np.linspace(50.0, 200.0, 20).tolist(),
            "ms2_normalized_intensities": np.linspace(0.1, 1.0, 20).tolist(),
        },
        {
            "inchikey14": dimer_ik,
            "normalized_smiles": dimer_only_smi,
            "adduct": "[2M+Ca]2+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": _exact_mass(dimer_only_smi) + 20.0,
            "collision_energy_ev": 20.0,
            "num_peaks": 20,
            "ms2_mzs": np.linspace(50.0, 100.0, 20).tolist(),
            "ms2_normalized_intensities": np.linspace(0.1, 1.0, 20).tolist(),
        },
        {
            "inchikey14": multi_ik,
            "normalized_smiles": multi_smi,
            "adduct": "[3M+Na]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": 3.0 * _exact_mass(multi_smi) + 22.9892,
            "collision_energy_ev": 20.0,
            "num_peaks": 40,
            "ms2_mzs": np.linspace(50.0, 170.0, 40).tolist(),
            "ms2_normalized_intensities": np.linspace(0.1, 1.0, 40).tolist(),
        },
        {
            "inchikey14": multi_ik,
            "normalized_smiles": multi_smi,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": _exact_mass(multi_smi) + PROTON,
            "collision_energy_ev": 10.0,
            "num_peaks": 250,
            "ms2_mzs": np.linspace(40.0, 178.0, 250).tolist(),
            "ms2_normalized_intensities": np.linspace(0.01, 1.0, 250).tolist(),
        },
        {
            "inchikey14": multi_ik,
            "normalized_smiles": multi_smi,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": _exact_mass(multi_smi) + PROTON,
            "collision_energy_ev": 15.0,
            "num_peaks": 3,
            "ms2_mzs": [60.0, 90.0, 120.0],
            "ms2_normalized_intensities": [0.2, 0.5, 1.0],
        },
        {
            "inchikey14": multi_ik,
            "normalized_smiles": multi_smi,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": _exact_mass(multi_smi) + PROTON,
            "collision_energy_ev": 20.0,
            "num_peaks": 36,
            "ms2_mzs": np.linspace(45.0, 175.0, 36).tolist(),
            "ms2_normalized_intensities": np.linspace(0.05, 1.0, 36).tolist(),
        },
        {
            "inchikey14": multi_ik,
            "normalized_smiles": multi_smi,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "Q-TOF",
            "precursor_mz": _exact_mass(multi_smi) + PROTON,
            "collision_energy_ev": 30.0,
            "num_peaks": 42,
            "ms2_mzs": np.linspace(45.0, 175.0, 42).tolist(),
            "ms2_normalized_intensities": np.linspace(0.05, 1.0, 42).tolist(),
        },
        {
            "inchikey14": far_ik,
            "normalized_smiles": far_smi,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "Orbitrap",
            "precursor_mz": 200.0 + PROTON,
            "collision_energy_ev": 20.0,
            "num_peaks": 8,
            "ms2_mzs": [65.0, 80.0, 95.0, 110.0, 125.0, 140.0, 155.0, 170.0],
            "ms2_normalized_intensities": [0.3, 0.5, 0.7, 1.0, 0.8, 0.6, 0.4, 0.2],
        },
    ]
    train_p = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(train_p)

    idx = ae.AnalogIndex(train_p, max_reps=2, device="cpu", use_own_map=False)
    for pol in (1, -1):
        pidx = idx.by_pol[pol]
        for add in pidx.adducts:
            assert not ae._is_multimer_adduct(str(add))
        assert dimer_ik not in set(pidx.keys.tolist())

    pos_idx = idx.by_pol[1]
    multi_rows = [int(r) for r, k in zip(pos_idx.row_ids.tolist(), pos_idx.keys.tolist(), strict=True) if k == multi_ik]
    assert sorted(multi_rows) == [6, 7]

    q_far = pl.DataFrame(
        [
            {
                "molecule_id": "Q_FAR",
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": 460.0 + PROTON,
                "ms2_mzs": [65.0, 80.0, 95.0, 110.0, 125.0, 140.0, 155.0, 170.0],
                "ms2_normalized_intensities": [0.3, 0.5, 0.7, 1.0, 0.8, 0.6, 0.4, 0.2],
            }
        ]
    )
    hits = idx.search_batch(q_far, np.zeros(0, dtype=np.int64), hidden_electron_shift=False)
    assert any(h["ref_key"] == far_ik for h in hits)


@pytest.mark.parametrize("with_build_json", [True, False])
def test_gnps_extlib_sqrt_squaring_restores_self_similarity(tmp_path: Path, with_build_json: bool) -> None:
    smi = "COc1ccc2cc(O)ccc2c1"
    ik = _ik14(smi)
    pmz = _exact_mass(smi) + PROTON
    mzs = np.linspace(55.0, 165.0, 20, dtype=np.float32)
    i_lin = np.array(
        [1.0, 0.42, 0.25, 0.16, 0.11, 0.08, 0.06, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02, 0.018, 0.015, 0.012, 0.01, 0.008, 0.006, 0.005],
        dtype=np.float32,
    )
    i_sqrt = np.sqrt(i_lin).astype(np.float32)

    gnps_dir = tmp_path / f"gnps_{int(with_build_json)}"
    gnps_dir.mkdir()
    pl.DataFrame(
        [
            {
                "inchikey14": ik,
                "normalized_smiles": smi,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": pmz,
            }
        ]
    ).write_parquet(gnps_dir / "ext_meta.parquet")
    pad_m = np.zeros((1, 128), dtype=np.float32)
    pad_i = np.zeros((1, 128), dtype=np.float32)
    pad_m[0, : len(mzs)] = mzs
    pad_i[0, : len(i_sqrt)] = i_sqrt
    np.save(gnps_dir / "ext_mz.npy", pad_m)
    np.save(gnps_dir / "ext_in.npy", pad_i)
    if with_build_json:
        (gnps_dir / "BUILD.json").write_text(
            json.dumps({"format": "ext_mz/ext_in float32 [N,128], m/z ascending, sqrt(intensity/max), zero padded"}),
            encoding="utf-8",
        )

    ext_smiles: dict[str, str] = {}
    cmz, cin, clen, *_ = ae._load_gnps_extlib(
        gnps_dir,
        {},
        2,
        ext_smiles,
        cache_path=None,
        write_cache=False,
    )
    assert len(clen) == 1
    q_mz, q_in = ae.clean_weighted(mzs, i_lin, pmz)
    sj_fixed, _, _, _, _ = ae.modified_entropy_pair(q_mz, q_in, cmz, cin, 0.0, ae.TOL)
    assert sj_fixed == pytest.approx(1.0, abs=1e-5)

    bad_mz, bad_in = ae.clean_weighted(mzs, i_sqrt, pmz)
    sj_buggy, _, _, _, _ = ae.modified_entropy_pair(q_mz, q_in, bad_mz, bad_in, 0.0, ae.TOL)
    assert sj_buggy < 0.97

    lin_dir = tmp_path / f"gnps_lin_{int(with_build_json)}"
    lin_dir.mkdir()
    pl.DataFrame(
        [
            {
                "inchikey14": ik,
                "normalized_smiles": smi,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": pmz,
            }
        ]
    ).write_parquet(lin_dir / "ext_meta.parquet")
    pad_il = np.zeros((1, 128), dtype=np.float32)
    pad_il[0, : len(i_lin)] = i_lin
    np.save(lin_dir / "ext_mz.npy", pad_m)
    np.save(lin_dir / "ext_in.npy", pad_il)
    (lin_dir / "BUILD.json").write_text(json.dumps({"format": "linear intensity/max"}), encoding="utf-8")
    lmz, lin_w, *_ = ae._load_gnps_extlib(lin_dir, {}, 2, {}, cache_path=None, write_cache=False)
    sj_lin, _, _, _, _ = ae.modified_entropy_pair(q_mz, q_in, lmz, lin_w, 0.0, ae.TOL)
    assert sj_lin == pytest.approx(1.0, abs=1e-5)


def test_vectorized_formula_consistency_bit_exact_and_fast() -> None:
    rng = np.random.default_rng(1234)
    fc = rng.integers(0, 35, size=(160, 16), dtype=np.int16)
    fr = rng.integers(0, 35, size=(64, 16), dtype=np.int16)
    fc[:, 9:] = 0
    fr[:, 9:] = 0
    fc[0] = 0
    fr[0] = 0
    fc[1] = fr[1]
    n_inj = min(40, len(asc.EDIT_FORMULA_DELTAS))
    for k in range(n_inj):
        fc[2 + k] = fr[2 + (k % 30)] + asc.EDIT_FORMULA_DELTAS[k]
    fc[50, 0] = 400
    fc[50, 1] = 400
    fr[50, 0] = 1
    fr[50, 1] = 1

    exp_dm = rng.uniform(-120.0, 120.0, size=64)
    exp_dm[3] = float("nan")
    exp_dm[1] = 0.0
    for k in range(10):
        d = fc[2 + k].astype(np.float64) - fr[2 + k].astype(np.float64)
        exp_dm[2 + k] = float(d @ ELEMENT_MASSES)

    ref_no = _ref_formula_consistency(fc, fr)
    got_no = asc.formula_consistency_matrix(fc, fr)
    assert np.array_equal(got_no, ref_no)

    ref_dm = _ref_formula_consistency(fc, fr, expected_delta_mass=exp_dm)
    got_dm = asc.formula_consistency_matrix(fc, fr, expected_delta_mass=exp_dm)
    assert np.allclose(got_dm, ref_dm, rtol=1e-6, atol=1e-7)

    t0 = time.perf_counter()
    for _ in range(25):
        _ref_formula_consistency(fc, fr, expected_delta_mass=exp_dm)
    t_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(25):
        asc.formula_consistency_matrix(fc, fr, expected_delta_mass=exp_dm)
    t_fast = time.perf_counter() - t1

    assert t_fast < 0.25
    assert t_ref / max(t_fast, 1e-6) > 10.0


def test_atompair_fp_integration_and_ext_canon_zero_miss_on_train_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)Oc1ccccc1C(=O)OC",
        "c1ccc2ccccc2c1",
        "CCCCCCCCCCCC(=O)O",
    ]
    packed, forms, valid = asc.compute_multi_fp(smis, workers=1)
    assert packed.shape == (len(smis), asc.FP_TOTAL_BYTES)
    assert asc.FP_TOTAL_BYTES == asc.FP_LEGACY_BYTES + asc.FP_NBITS_AP // 8
    assert valid.all()
    assert forms.shape == (len(smis), 16)
    assert packed[:, asc.FP_LEGACY_BYTES :].sum() > 0

    dev = torch.device("cpu")
    t_m2_5, t_mu_5 = asc.multi_fp_tanimoto(packed, packed, device=dev)
    assert np.allclose(np.diag(t_m2_5), 1.0, atol=1e-5)
    assert np.allclose(np.diag(t_mu_5), 1.0, atol=1e-5)
    t_m2_ap0, t_mu_ap0 = asc.multi_fp_tanimoto(
        packed, packed, weights=(0.45, 0.25, 0.20, 0.10, 0.0), device=dev
    )
    assert np.allclose(t_m2_5, t_m2_ap0)
    assert not np.allclose(t_mu_5, t_mu_ap0)

    legacy_packed = packed[:, : asc.FP_LEGACY_BYTES]
    t_m2_leg, t_mu_leg = asc.multi_fp_tanimoto(legacy_packed, legacy_packed, device=dev)
    assert np.allclose(t_m2_leg, t_m2_5)
    assert np.allclose(np.diag(t_mu_leg), 1.0, atol=1e-5)

    smi_train = "Oc1ccccn1"
    smi_cached = "Cc1ccc(O)cc1"
    smi_novel = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
    ik_train = _ik14(smi_train)
    ik_cached = _ik14(smi_cached)
    ik_novel = _ik14(smi_novel)

    train_p = tmp_path / "train.parquet"
    pl.DataFrame(
        [
            {
                "inchikey14": ik_train,
                "normalized_smiles": smi_train,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_type": "Orbitrap",
                "precursor_mz": _exact_mass(smi_train) + PROTON,
                "collision_energy_ev": 20.0,
                "num_peaks": 3,
                "ms2_mzs": [45.0, 65.0, 80.0],
                "ms2_normalized_intensities": [0.3, 0.7, 1.0],
            }
        ]
    ).write_parquet(train_p)

    cache_p = tmp_path / "ext_canon.parquet"
    pl.DataFrame({"raw_ik14": [ik_cached], "canon_key": [ik_cached]}).write_parquet(cache_p)

    mb_p = tmp_path / "ext_massbank.parquet"
    pl.DataFrame(
        [
            {
                "inchikey": f"{ik_train}-UHFFFAOYSA-N",
                "smiles": smi_train,
                "precursor_mz": _exact_mass(smi_train) + PROTON,
                "exact_mass": _exact_mass(smi_train),
                "adduct": "[M+H]+",
                "ion_mode": "POSITIVE",
                "ms_type": "MS2",
                "instrument_type": "Q-TOF",
                "collision_energy": "20 eV",
                "num_peaks": 3,
                "mzs": [45.0, 65.0, 80.0],
                "intensities": [10.0, 50.0, 100.0],
            },
            {
                "inchikey": f"{ik_cached}-UHFFFAOYSA-N",
                "smiles": smi_cached,
                "precursor_mz": _exact_mass(smi_cached) + PROTON,
                "exact_mass": _exact_mass(smi_cached),
                "adduct": "[M+H]+",
                "ion_mode": "POSITIVE",
                "ms_type": "MS2",
                "instrument_type": "Q-TOF",
                "collision_energy": "20 eV",
                "num_peaks": 3,
                "mzs": [50.0, 70.0, 90.0],
                "intensities": [10.0, 50.0, 100.0],
            },
        ]
    ).write_parquet(mb_p)

    gnps_dir = tmp_path / "extlib_gnps"
    gnps_dir.mkdir()
    pl.DataFrame(
        [
            {
                "inchikey14": ik_train,
                "normalized_smiles": smi_train,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": _exact_mass(smi_train) + PROTON,
            },
            {
                "inchikey14": ik_novel,
                "normalized_smiles": smi_novel,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": _exact_mass(smi_novel) + PROTON,
            },
        ]
    ).write_parquet(gnps_dir / "ext_meta.parquet")
    gmz = np.zeros((2, 128), dtype=np.float32)
    gin = np.zeros((2, 128), dtype=np.float32)
    gmz[0, :3] = [45.0, 65.0, 80.0]
    gin[0, :3] = [0.5, 0.8, 1.0]
    gmz[1, :3] = [70.0, 120.0, 161.0]
    gin[1, :3] = [0.4, 0.7, 1.0]
    np.save(gnps_dir / "ext_mz.npy", gmz)
    np.save(gnps_dir / "ext_in.npy", gin)

    canon_calls: list[list[tuple[str, str]]] = []
    orig_chunk = ae._canon_ik_chunk

    def _spy_canon(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        canon_calls.append(list(pairs))
        return orig_chunk(pairs)

    monkeypatch.setattr(ae, "_canon_ik_chunk", _spy_canon)
    ae.AnalogIndex(
        train_p,
        device="cpu",
        ext_gnps_dir=gnps_dir,
        ext_mb_path=mb_p,
        ext_canon_cache=cache_p,
        write_ext_canon_cache=False,
        use_own_map=False,
    )
    called_iks = {ik for batch in canon_calls for ik, _ in batch}
    assert ik_train not in called_iks
    assert ik_cached not in called_iks
    assert called_iks == {ik_novel}

    canon_calls.clear()
    ae.AnalogIndex(
        train_p,
        device="cpu",
        ext_mb_path=mb_p,
        ext_canon_cache=cache_p,
        write_ext_canon_cache=False,
        use_own_map=False,
    )
    assert canon_calls == []


def test_single_smooth_002_bin_width_kernel() -> None:
    assert abs(ae.BIN_WIDTH - 0.02) < 1e-9
    assert ae.N_BINS == 75000
    x = torch.zeros((10, 1), dtype=torch.float32)
    x[5, 0] = 1.0
    sm = ae._apply_bin_smooth(x).squeeze(1).numpy()
    assert sm[3] == 0.0
    assert sm[4] == pytest.approx(0.25)
    assert sm[5] == pytest.approx(1.0)
    assert sm[6] == pytest.approx(0.25)
    assert sm[7] == 0.0


def test_gnps_sqrt_heuristic_p10_guard_and_formula_shape_validation(tmp_path: Path) -> None:
    gmz = np.zeros((1, 128), dtype=np.float32)
    gin_lin = np.zeros((1, 128), dtype=np.float32)
    vals_lin = np.array([1.0, 0.6, 0.4, 0.25, 0.15, 0.12, 0.01, 0.005], dtype=np.float32)
    gmz[0, : len(vals_lin)] = np.linspace(50.0, 190.0, len(vals_lin), dtype=np.float32)
    gin_lin[0, : len(vals_lin)] = vals_lin
    assert float(np.median(vals_lin)) > 0.08
    assert float(np.percentile(vals_lin, 10)) <= 0.02
    assert ae._is_gnps_sqrt_scaled(tmp_path / "no_build_lin", gmz, gin_lin) is False

    gin_sqrt = np.zeros((1, 128), dtype=np.float32)
    gin_sqrt[0, : len(vals_lin)] = np.sqrt(vals_lin)
    assert ae._is_gnps_sqrt_scaled(tmp_path / "no_build_sqrt", gmz, gin_sqrt) is True

    with pytest.raises(ValueError, match="2D arrays with 16 columns"):
        asc.formula_consistency_matrix(np.zeros((2, 12), dtype=np.int16), np.zeros((2, 16), dtype=np.int16))
    with pytest.raises(ValueError, match="2D arrays with 16 columns"):
        asc.formula_consistency_matrix(np.zeros((2, 16), dtype=np.int16), np.zeros((16,), dtype=np.int16))


def test_neighbor_propagation_no_double_shrinkage_and_exact_fluke_guard() -> None:
    t_m2 = np.array([[0.85]], dtype=np.float32)
    t_multi = np.array([[0.85]], dtype=np.float32)
    f_cons = np.array([[0.95]], dtype=np.float32)
    sv_raw = np.array([0.65], dtype=np.float32)
    nu = np.array([6], dtype=np.int32)
    ns = np.array([6], dtype=np.int32)
    nh = np.array([3], dtype=np.int32)
    plaus = np.array([False], dtype=np.bool_)

    pk = 12.0 / (12.0 + ae.PK_SHRINK_K)
    sj_v2 = np.minimum(1.0, sv_raw * pk * (1.0 + 0.08 * 2)).astype(np.float32)
    res_from_v2 = asc.neighbor_propagation_scores(
        t_m2, t_multi, f_cons, ["C1"], ["R1"], sj_v2, sv_raw * 0.5, sv_raw * 0.5, nu, ns, plaus, nh
    )
    res_from_raw = asc.neighbor_propagation_scores(
        t_m2, t_multi, f_cons, ["C1"], ["R1"], sj_v2, sv_raw * 0.5, sv_raw * 0.5, nu, ns, plaus, nh, sim_joint_raw=sv_raw
    )
    assert res_from_v2["joint_chem"][0] == pytest.approx(res_from_raw["joint_chem"][0], rel=1e-5)

    v1_w = (0.65 ** 2) * 1.15 * 1.10 * 0.90 * (1.0 + 0.12 * np.log1p(2.0))
    v1_jc = 0.85 * (0.65 + 0.35 * 0.95) * v1_w
    ratio = float(res_from_v2["joint_chem"][0]) / float(v1_jc)
    assert 0.85 <= ratio <= 1.25

    res_fluke_exact = asc.neighbor_propagation_scores(
        np.array([[1.0]], dtype=np.float32),
        np.array([[1.0]], dtype=np.float32),
        np.array([[1.0]], dtype=np.float32),
        ["K1"],
        ["K1"],
        np.array([0.95 * (1.0 / 3.5)], dtype=np.float32),
        np.array([0.95], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([True], dtype=np.bool_),
        np.array([1], dtype=np.int32),
        withhold_own=False,
    )
    assert res_fluke_exact["exact_lib_sim"][0] < 0.35
    assert res_fluke_exact["joint_chem_c1"][0] == pytest.approx(res_fluke_exact["joint_chem"][0])

