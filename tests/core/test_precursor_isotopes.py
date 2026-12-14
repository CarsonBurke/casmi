from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.core.chem import ELEMENT_INDEX, formula_vector, parse_formula
from casmi.core.isotopes import (
    DEFAULT_TOL_DA,
    DM_BR81,
    DM_C13,
    DM_C13_2,
    DM_CL37,
    DM_M3_CENTER,
    DM_O18,
    DM_S34,
    FEATURE_NAMES,
    M2_C13_HI,
    M2_HEAVY_LO,
    M2_SPLIT,
    MAX_ISO_RATIO,
    MIN_M0_REL,
    R2_HEAVY_VEC,
    R2_LIGHT_VEC,
    SCORE_NAMES,
    SIDECAR_PATH,
    SIDECAR_SCHEMA,
    _arrow_list_csr,
    _data_root,
    build_sidecar,
    extract_precursor_isotopes,
    extract_precursor_isotopes_batch,
    load_sidecar,
    score_candidate_isotopes,
    theoretical_precursor_isotopes,
)
from casmi.models.forward.isotopes import ISOTOPES, NUCLIDES


def _synth_spectrum(
    pmz: float,
    formula: str,
    m0_rel: float = 0.8,
    *,
    adduct: str | None = None,
    charge: int = 1,
    m0_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    counts = formula_vector(parse_formula(formula))
    t_m1, t_m2c, t_m2h = theoretical_precursor_isotopes(counts, adduct=adduct)
    inv_z = 1.0 / float(abs(charge))
    m0_mz = pmz + m0_shift
    mzs = [100.0, m0_mz]
    intens = [1.0, m0_rel]
    if t_m1 > 0:
        mzs.append(m0_mz + DM_C13 * inv_z)
        intens.append(m0_rel * float(t_m1))
    if t_m2h > 0:
        mzs.append(m0_mz + DM_CL37 * inv_z)
        intens.append(m0_rel * float(t_m2h))
    if t_m2c > 0:
        mzs.append(m0_mz + DM_C13_2 * inv_z)
        intens.append(m0_rel * float(t_m2c))
    mzs.append(m0_mz + DM_M3_CENTER * inv_z)
    intens.append(m0_rel * 0.01)
    return np.array(mzs, dtype=np.float64), np.array(intens, dtype=np.float64)


def test_nuclide_mass_deltas_and_r2_split():
    assert abs(DM_C13 - (NUCLIDES["C"][1][0] - 12.0)) < 1e-12
    assert M2_HEAVY_LO < DM_S34 < DM_CL37 < DM_BR81 < M2_SPLIT < DM_O18 < DM_C13_2 < M2_C13_HI
    assert np.allclose(R2_HEAVY_VEC + R2_LIGHT_VEC, ISOTOPES[:, 4], atol=1e-12)


def test_extract_synthetic_c_cl_br_s_isotopes_and_edge_cases():
    pmz = 350.1234
    for formula in ("C20H30O4", "C12H16Cl2O2", "C10H13BrO", "C14H20S2O3"):
        counts = formula_vector(parse_formula(formula))
        t_m1, t_m2c, t_m2h = theoretical_precursor_isotopes(counts)
        mzs, intens = _synth_spectrum(pmz, formula, m0_rel=0.5)
        feats = extract_precursor_isotopes(pmz, mzs, intens)
        assert feats.shape == (len(FEATURE_NAMES),)
        assert feats.dtype == np.float32
        assert np.isclose(feats[0], 0.5, atol=1e-5)
        assert np.isclose(feats[1], float(t_m1), atol=1e-5)
        assert np.isclose(feats[2], float(t_m2h), atol=1e-5)
        assert np.isclose(feats[3], float(t_m2c), atol=1e-5)
        assert np.isclose(feats[4], 0.01, atol=1e-5)
        assert feats[5] == 1.0

    no_m0 = extract_precursor_isotopes(pmz, np.array([100.0, pmz + DM_C13]), np.array([1.0, 0.2]))
    assert np.all(no_m0 == 0.0)

    m0_only = extract_precursor_isotopes(pmz, np.array([100.0, pmz]), np.array([1.0, 0.4]))
    assert np.isclose(m0_only[0], 0.4, atol=1e-6)
    assert np.all(m0_only[1:] == 0.0)

    m3_only = extract_precursor_isotopes(
        pmz,
        np.array([100.0, pmz, pmz + DM_M3_CENTER]),
        np.array([1.0, 0.5, 0.05]),
    )
    assert np.isclose(m3_only[0], 0.5, atol=1e-6)
    assert np.isclose(m3_only[4], 0.1, atol=1e-6)
    assert m3_only[5] == 0.0

    low_m0 = extract_precursor_isotopes(
        pmz,
        np.array([100.0, pmz, pmz + DM_C13, pmz + DM_CL37]),
        np.array([1.0, MIN_M0_REL * 0.5, 0.02, 0.03]),
    )
    assert np.isclose(low_m0[0], MIN_M0_REL * 0.5, atol=1e-6)
    assert np.all(low_m0[1:] == 0.0)

    extreme = extract_precursor_isotopes(
        pmz,
        np.array([100.0, pmz, pmz + DM_C13 - 0.002, pmz + DM_C13 + 0.002, pmz + DM_BR81 - 0.001, pmz + DM_BR81 + 0.001, np.nan]),
        np.array([50.0, 1.0, 80.0, 80.0, 80.0, 80.0, 1.0]),
    )
    assert np.all(np.isfinite(extreme))
    assert extreme[1] == MAX_ISO_RATIO
    assert extreme[2] == MAX_ISO_RATIO

    with pytest.raises(ValueError, match="tol_da"):
        extract_precursor_isotopes(pmz, np.array([pmz]), np.array([1.0]), tol_da=0.0001)
    with pytest.raises(ValueError, match="tol_da"):
        extract_precursor_isotopes(pmz, np.array([pmz]), np.array([1.0]), tol_da=0.5)
    with pytest.raises(ValueError, match="charge"):
        extract_precursor_isotopes(pmz, np.array([pmz]), np.array([1.0]), charge=0)


def test_dominant_m0_peak_and_m0_mz_anchoring():
    pmz = 400.2000
    m0_true = pmz + 0.006
    mzs = np.array(
        [
            100.0,
            pmz - 0.004,
            m0_true,
            pmz + 0.009,
            m0_true + DM_C13,
            m0_true + DM_CL37,
            m0_true + DM_C13_2,
        ],
        dtype=np.float64,
    )
    intens = np.array([1.0, 0.25, 0.80, 0.15, 0.16, 0.24, 0.04], dtype=np.float64)
    feats = extract_precursor_isotopes(pmz, mzs, intens)
    assert np.isclose(feats[0], 0.80, atol=1e-6)
    assert feats[0] <= 1.0
    assert np.isclose(feats[1], 0.16 / 0.80, atol=1e-5)
    assert np.isclose(feats[2], 0.24 / 0.80, atol=1e-5)
    assert np.isclose(feats[3], 0.04 / 0.80, atol=1e-5)
    assert feats[5] == 1.0


def test_adduct_and_doubly_charged_extraction_and_scoring():
    counts_cho = formula_vector(parse_formula("C15H22O4"))
    pmz = 305.115

    mzs_k, ins_k = _synth_spectrum(pmz, "C15H22O4", m0_rel=0.7, adduct="[M+K]+")
    obs_k = extract_precursor_isotopes(pmz, mzs_k, ins_k, adduct="[M+K]+")
    sc_k_naive = score_candidate_isotopes(obs_k, counts_cho)
    sc_k_adduct = score_candidate_isotopes(obs_k, counts_cho, adduct="[M+K]+")
    assert abs(float(sc_k_adduct[-1])) < 1e-6
    assert float(sc_k_adduct[5]) > float(sc_k_naive[5]) + 2.0

    mzs_cl, ins_cl = _synth_spectrum(pmz, "C15H22O4", m0_rel=0.7, adduct="[M+Cl]-")
    obs_cl = extract_precursor_isotopes(pmz, mzs_cl, ins_cl, adduct="[M+Cl]-")
    sc_cl_naive = score_candidate_isotopes(obs_cl, counts_cho)
    sc_cl_adduct = score_candidate_isotopes(obs_cl, counts_cho, adduct="[M+Cl]-")
    assert abs(float(sc_cl_adduct[-1])) < 1e-6
    assert float(sc_cl_adduct[5]) > float(sc_cl_naive[5]) + 10.0

    t_m1_fa, _, _ = theoretical_precursor_isotopes(counts_cho, adduct="[M+CH2O2-H]-")
    t_m1_base, _, _ = theoretical_precursor_isotopes(counts_cho)
    assert float(t_m1_fa) > float(t_m1_base) + 0.01

    counts_h0 = np.zeros(len(ELEMENT_INDEX), dtype=np.int16)
    counts_h0[ELEMENT_INDEX["C"]] = 6
    t_m1_neg, t_m2c_neg, t_m2h_neg = theoretical_precursor_isotopes(counts_h0, adduct="[M-H]-")
    assert np.isfinite(t_m1_neg) and np.isfinite(t_m2c_neg) and np.isfinite(t_m2h_neg)

    mzs_z2, ins_z2 = _synth_spectrum(250.1, "C12H16Cl2O2", m0_rel=0.6, adduct="[M+2H]2+", charge=2)
    obs_z2 = extract_precursor_isotopes(250.1, mzs_z2, ins_z2, adduct="[M+2H]2+")
    t1, t2c, t2h = theoretical_precursor_isotopes(formula_vector(parse_formula("C12H16Cl2O2")), adduct="[M+2H]2+")
    assert np.isclose(obs_z2[1], float(t1), atol=1e-5)
    assert np.isclose(obs_z2[2], float(t2h), atol=1e-5)
    assert np.isclose(obs_z2[3], float(t2c), atol=1e-5)
    assert obs_z2[5] == 1.0
    sc_z2 = score_candidate_isotopes(obs_z2, formula_vector(parse_formula("C12H16Cl2O2")), adduct="[M+2H]2+")
    assert abs(float(sc_z2[-1])) < 1e-6

    batch_obs = np.stack([obs_k, obs_cl], axis=0)
    batch_counts = np.stack([counts_cho, counts_cho], axis=0)
    batch_sc = score_candidate_isotopes(batch_obs, batch_counts, adduct=["[M+K]+", "[M+Cl]-"])
    assert batch_sc.shape == (2, len(SCORE_NAMES))
    assert np.all(np.abs(batch_sc[:, -1]) < 1e-6)


def test_score_candidate_isotopes_separation_broadcasting_and_nonfinite_guard():
    formulas = ["C20H30O4", "C12H16Cl2O2", "C10H13BrO", "C14H20S2O3", "C38H60O4"]
    counts = np.stack([formula_vector(parse_formula(f)) for f in formulas], axis=0)
    pmz = 400.2

    for idx, form in enumerate(formulas):
        mzs, intens = _synth_spectrum(pmz, form, m0_rel=0.7)
        obs = extract_precursor_isotopes(pmz, mzs, intens)
        scores = score_candidate_isotopes(obs, counts)
        assert scores.shape == (len(formulas), len(SCORE_NAMES))
        assert scores.dtype == np.float32
        assert np.all(np.isfinite(scores))
        ll_total = scores[:, -1]
        assert int(np.argmax(ll_total)) == idx
        assert abs(float(ll_total[idx])) < 1e-6
        others = np.delete(ll_total, idx)
        assert np.all(others < -0.15), (form, ll_total)

    batch_obs = np.stack(
        [extract_precursor_isotopes(pmz, *_synth_spectrum(pmz, f)) for f in formulas],
        axis=0,
    )
    pair_scores = score_candidate_isotopes(batch_obs, counts)
    assert pair_scores.shape == (len(formulas), len(SCORE_NAMES))
    assert np.all(np.abs(pair_scores[:, -1]) < 1e-6)

    grid_scores = score_candidate_isotopes(batch_obs[:, None, :], counts[None, :, :])
    assert grid_scores.shape == (len(formulas), len(formulas), len(SCORE_NAMES))
    assert np.array_equal(np.argmax(grid_scores[:, :, -1], axis=1), np.arange(len(formulas)))

    neutral_obs = np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert np.all(score_candidate_isotopes(neutral_obs, counts) == 0.0)

    low_m0_obs = np.array([0.005, 0.2, 0.3, 0.02, 0.0, 1.0], dtype=np.float32)
    assert np.all(score_candidate_isotopes(low_m0_obs, counts) == 0.0)

    nan_obs = np.array([np.nan, np.inf, -np.inf, 0.1, 0.0, 1.0], dtype=np.float32)
    nan_scores = score_candidate_isotopes(nan_obs, counts)
    assert np.all(np.isfinite(nan_scores)) and np.all(nan_scores == 0.0)


def test_arrow_list_csr_handles_sliced_list_array():
    full = pa.array([[10.0, 20.0], [30.0, 40.0, 50.0], [60.0], [70.0, 80.0]], type=pa.list_(pa.float64()))
    sliced = pa.chunked_array([full.slice(1, 2)])
    off, vals = _arrow_list_csr(sliced)
    assert np.array_equal(off, np.array([0, 3, 4], dtype=np.int64))
    assert np.array_equal(vals, np.array([30.0, 40.0, 50.0, 60.0], dtype=np.float64))


def test_build_sidecar_synthetic_and_atomic_load(tmp_path: Path):
    formulas = ["C20H30O4", "C12H16Cl2O2", "C10H13BrO", "C14H20S2O3", "C8H10N4O2"]
    pmzs = [301.2, 263.05, 229.02, 285.1, 195.09]
    mzs_list = []
    ins_list = []
    for p, f in zip(pmzs, formulas, strict=True):
        m, iv = _synth_spectrum(p, f, m0_rel=0.6)
        mzs_list.append(m.tolist())
        ins_list.append(iv.tolist())

    raw_table = pa.table(
        {
            "precursor_mz": pa.array(pmzs, type=pa.float64()),
            "ms2_mzs": pa.array(mzs_list, type=pa.list_(pa.float64())),
            "ms2_normalized_intensities": pa.array(ins_list, type=pa.list_(pa.float64())),
        }
    )
    raw_path = tmp_path / "train.parquet"
    pq.write_table(raw_table, raw_path, row_group_size=2)

    sel = [3, 0, 4, 1]
    meta_path = tmp_path / "meta.parquet"
    pl.DataFrame(
        {
            "spec_id": pl.Series(sel, dtype=pl.UInt32),
            "precursor_mz": pl.Series([pmzs[i] for i in sel], dtype=pl.Float64),
        }
    ).write_parquet(meta_path)

    out_path = tmp_path / "sidecar.npy"
    stats = build_sidecar(raw_path, meta_path, out_path, tol_da=DEFAULT_TOL_DA)
    assert stats["schema"] == SIDECAR_SCHEMA
    assert stats["rows"] == len(sel)
    assert not list(tmp_path.glob(".*.tmp"))

    loaded = load_sidecar(out_path)
    assert loaded.shape == (len(sel), len(FEATURE_NAMES))
    assert loaded.dtype == np.float16

    for out_i, raw_i in enumerate(sel):
        expected = extract_precursor_isotopes(pmzs[raw_i], mzs_list[raw_i], ins_list[raw_i]).astype(np.float16)
        assert np.array_equal(loaded[out_i], expected)

    bad_meta = tmp_path / "bad_meta.parquet"
    pl.DataFrame(
        {
            "spec_id": pl.Series([0, 1], dtype=pl.UInt32),
            "precursor_mz": pl.Series([pmzs[0], pmzs[1] + 5.0], dtype=pl.Float64),
        }
    ).write_parquet(bad_meta)
    with pytest.raises(ValueError, match="precursor_mz mismatch"):
        build_sidecar(raw_path, bad_meta, tmp_path / "bad.npy")

    off, mzv = _arrow_list_csr(raw_table.column("ms2_mzs"))
    _, inv = _arrow_list_csr(raw_table.column("ms2_normalized_intensities"))
    batch = extract_precursor_isotopes_batch(
        np.asarray(pmzs),
        off,
        mzv,
        inv,
        selected=np.asarray(sel, dtype=np.int64),
    )
    assert np.array_equal(batch.astype(np.float16), np.asarray(loaded))


def test_real_train_parquet_row_alignment_and_sidecar_parity():
    data = _data_root()
    raw_path = data / "raw/competition/train.parquet"
    meta_path = data / "corpus/spectra_store/meta.parquet"
    if not (raw_path.is_file() and meta_path.is_file() and SIDECAR_PATH.is_file()):
        pytest.skip("real competition train parquet or sidecar not present")

    sidecar = load_sidecar(SIDECAR_PATH)
    meta = pl.read_parquet(meta_path, columns=["spec_id", "precursor_mz"])
    assert sidecar.shape == (meta.height, len(FEATURE_NAMES))
    assert sidecar.dtype == np.float16
    assert np.all(np.isfinite(sidecar))
    assert float(np.asarray(sidecar[:, 0]).max()) <= 1.0

    pf = pq.ParquetFile(raw_path)
    spec_ids = meta["spec_id"].to_numpy()
    pmzs = meta["precursor_mz"].to_numpy()
    rg0_n = pf.metadata.row_group(0).num_rows
    in_rg0 = np.flatnonzero(spec_ids < rg0_n)
    with_m2h = in_rg0[np.asarray(sidecar[in_rg0, 2]) > 0][:10]
    with_m2c = in_rg0[np.asarray(sidecar[in_rg0, 3]) > 0][:10]
    sample_rows = np.unique(np.concatenate([in_rg0[:10], with_m2h, with_m2c]))
    assert len(sample_rows) >= 15

    rg0 = pf.read_row_group(0, columns=["precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
    raw_pmz = rg0.column("precursor_mz").to_numpy(zero_copy_only=False)
    raw_mzs = rg0.column("ms2_mzs")
    raw_ins = rg0.column("ms2_normalized_intensities")

    for r in sample_rows.tolist():
        sid = int(spec_ids[r])
        assert abs(float(pmzs[r]) - float(raw_pmz[sid])) < 1e-12
        expected = extract_precursor_isotopes(
            float(raw_pmz[sid]),
            raw_mzs[sid].as_py(),
            raw_ins[sid].as_py(),
        ).astype(np.float16)
        assert np.array_equal(np.asarray(sidecar[r]), expected)
