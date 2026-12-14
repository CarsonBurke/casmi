from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.core.chem import formula_vector, parse_formula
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
    R2_HEAVY_VEC,
    R2_LIGHT_VEC,
    SCORE_NAMES,
    SIDECAR_PATH,
    SIDECAR_SCHEMA,
    _data_root,
    build_sidecar,
    extract_precursor_isotopes,
    extract_precursor_isotopes_batch,
    load_sidecar,
    score_candidate_isotopes,
    theoretical_precursor_isotopes,
)
from casmi.models.forward.isotopes import ISOTOPES, NUCLIDES


def _synth_spectrum(pmz: float, formula: str, m0_rel: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    counts = formula_vector(parse_formula(formula))
    t_m1, t_m2c, t_m2h = theoretical_precursor_isotopes(counts)
    mzs = [100.0, pmz]
    intens = [1.0, m0_rel]
    if t_m1 > 0:
        mzs.append(pmz + DM_C13)
        intens.append(m0_rel * float(t_m1))
    if t_m2h > 0:
        mzs.append(pmz + DM_CL37)
        intens.append(m0_rel * float(t_m2h))
    if t_m2c > 0:
        mzs.append(pmz + DM_C13_2)
        intens.append(m0_rel * float(t_m2c))
    mzs.append(pmz + DM_M3_CENTER)
    intens.append(m0_rel * 0.01)
    return np.array(mzs, dtype=np.float64), np.array(intens, dtype=np.float64)


def test_nuclide_mass_deltas_and_r2_split():
    assert abs(DM_C13 - (NUCLIDES["C"][1][0] - 12.0)) < 1e-12
    assert M2_HEAVY_LO < DM_S34 < DM_CL37 < DM_BR81 < M2_SPLIT < DM_O18 < DM_C13_2 < M2_C13_HI
    assert np.allclose(R2_HEAVY_VEC + R2_LIGHT_VEC, ISOTOPES[:, 4], atol=1e-12)


def test_extract_synthetic_c_cl_br_s_isotopes():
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

    extreme = extract_precursor_isotopes(
        pmz,
        np.array([pmz, pmz + DM_C13, pmz + DM_BR81, np.nan]),
        np.array([1e-6, 1.0, 1.0, 1.0]),
    )
    assert np.all(np.isfinite(extreme))
    assert extreme[1] == MAX_ISO_RATIO
    assert extreme[2] == MAX_ISO_RATIO


def test_score_candidate_isotopes_separation_and_broadcasting():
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
    neutral_scores = score_candidate_isotopes(neutral_obs, counts)
    assert np.all(neutral_scores == 0.0)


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

    mzl = raw_table.column("ms2_mzs").combine_chunks()
    inl = raw_table.column("ms2_normalized_intensities").combine_chunks()
    off = mzl.offsets.to_numpy().astype(np.int64)
    batch = extract_precursor_isotopes_batch(
        np.asarray(pmzs),
        off,
        mzl.values.to_numpy(zero_copy_only=False),
        inl.values.to_numpy(zero_copy_only=False),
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
