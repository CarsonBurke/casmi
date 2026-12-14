from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.core.chem import ELECTRON, PROTON
from casmi.pipeline.crossfit import analog_engine, c1_gate, catalogue


def _write_mini_train(path: Path) -> None:
    df = pl.DataFrame(
        {
            "molecule_id": ["m_cat", "m_ani", "m_neu"],
            "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "normalized_smiles": ["C[N+](C)(C)CC(=O)O", "CC(=O)[O-]", "CCO"],
            "molecular_formula": ["C20H18NO4", "C15H15O6", "C20H17NO4"],
            "exact_mass": [336.123034, 291.087412, 335.115758],
            "ionization_mode": ["positive", "negative", "positive"],
            "adduct": ["[M]+", "[M]-", "[M+H]+"],
            "precursor_mz": [336.123034, 291.087412, 335.115758 + PROTON],
            "ms2_mzs": [
                [149.023, 278.081, 320.092, 336.123],
                [121.029, 203.071, 247.097, 291.087],
                [111.044, 199.075, 255.102, 336.123],
            ],
            "ms2_normalized_intensities": [
                [0.4, 0.8, 1.0, 0.5],
                [0.5, 0.9, 1.0, 0.4],
                [0.3, 0.7, 1.0, 0.6],
            ],
        }
    )
    df.write_parquet(path)


def test_library_index_m_ion_pos_and_neg_lookup(tmp_path: Path) -> None:
    tr = tmp_path / "train.parquet"
    _write_mini_train(tr)
    lib = c1_gate.LibraryIndex(tr)

    pmz_cat = 336.123034
    qn_cat = pmz_cat - PROTON
    refs_default = lib.candidates(qn_cat, 1, False, precursor_mz=pmz_cat)
    assert 0 not in refs_default.tolist()
    assert 2 in refs_default.tolist()

    refs_mion = lib.candidates(
        qn_cat, 1, False, precursor_mz=pmz_cat, include_m_ion=True, query_adduct="[M+H]+"
    )
    assert 0 in refs_mion.tolist()
    assert 2 in refs_mion.tolist()

    refs_na = lib.candidates(
        pmz_cat - 22.989218, 1, False, precursor_mz=pmz_cat, include_m_ion=True, query_adduct="[M+Na]+"
    )
    assert 0 not in refs_na.tolist()

    q_df = pl.DataFrame(
        {
            "molecule_id": ["q_cat_as_mh", "q_ani_as_m_minus_h"],
            "ionization_mode": ["positive", "negative"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "precursor_mz": [336.1231, 291.0875],
            "ms2_mzs": [
                [149.023, 278.081, 320.092, 336.123],
                [121.029, 203.071, 247.097, 291.087],
            ],
            "ms2_normalized_intensities": [
                [0.4, 0.8, 1.0, 0.5],
                [0.5, 0.9, 1.0, 0.4],
            ],
        }
    )
    pref = lib.candidate_rows_for_df(q_df)
    assert 0 in pref
    assert 1 in pref

    for rm in ("v2", "v1"):
        res = c1_gate.search_library(q_df, lib, rank_mode=rm, hidden_electron_shift=False)
        hits_pos = res["q_cat_as_mh"]
        assert hits_pos[0]["ik14"] == "AAAAAAAAAAAAAA"
        assert hits_pos[0]["same_adduct"] == pytest.approx(1.0)
        assert hits_pos[0]["pmz_err_ppm"] < 1.0
        assert hits_pos[0]["s_noprec"] > 0.95

        hits_neg = res["q_ani_as_m_minus_h"]
        assert hits_neg[0]["ik14"] == "BBBBBBBBBBBBBB"
        assert hits_neg[0]["same_adduct"] == pytest.approx(1.0)
        assert hits_neg[0]["pmz_err_ppm"] < 1.0
        assert hits_neg[0]["s_noprec"] > 0.95


def test_m_ion_multi_adduct_ppm_and_explicit_electron_shift(tmp_path: Path) -> None:
    tr = tmp_path / "train.parquet"
    _write_mini_train(tr)
    lib = c1_gate.LibraryIndex(tr)

    pmz_edge = 336.123034 + c1_gate.WINDOW_DA + 0.5 * ELECTRON
    q_shift = pl.DataFrame(
        {
            "molecule_id": ["q_edge", "q_multi", "q_multi"],
            "ionization_mode": ["positive", "positive", "positive"],
            "adduct": ["[M+H]+", "[M+H]+", "[M+Na]+"],
            "precursor_mz": [pmz_edge, 336.1231, 336.123034 + 22.989218],
            "ms2_mzs": [
                [149.023 + ELECTRON, 278.081 + ELECTRON, 320.092 + ELECTRON, pmz_edge],
                [149.023, 278.081, 320.092, 336.123],
                [149.023, 278.081, 320.092, 359.112],
            ],
            "ms2_normalized_intensities": [
                [0.4, 0.8, 1.0, 0.5],
                [0.4, 0.8, 1.0, 0.5],
                [0.4, 0.8, 1.0, 0.5],
            ],
        }
    )
    res_sh = c1_gate.search_library(
        q_shift.filter(pl.col("molecule_id") == "q_edge"),
        lib,
        rank_mode="v2",
        hidden_electron_shift=True,
    )
    assert res_sh["q_edge"][0]["ik14"] == "AAAAAAAAAAAAAA"

    res_multi = c1_gate.search_library(
        q_shift.filter(pl.col("molecule_id") == "q_multi"),
        lib,
        rank_mode="v2",
        hidden_electron_shift=False,
    )
    assert res_multi["q_multi"][0]["ik14"] == "AAAAAAAAAAAAAA"
    assert res_multi["q_multi"][0]["pmz_err_ppm"] < 5.0


def test_extra_parquet_is_dimer_respected(tmp_path: Path) -> None:
    tr = tmp_path / "train.parquet"
    _write_mini_train(tr)
    extra_pq = tmp_path / "open_ext_wave2_ms2_hr.parquet"
    pl.DataFrame(
        {
            "source": ["enveda180_neg_timstof_dimer", "hmdb_exp_hr_netnew"],
            "metric_key": ["DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE"],
            "inchikey14": ["DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE"],
            "normalized_smiles": ["CCCCCCCC(=O)O", "CCCCCC(=O)O"],
            "molecular_formula": ["C8H16O2", "C6H12O2"],
            "mass": [144.11503, 116.08373],
            "ionization_mode": ["negative", "negative"],
            "instrument_type": ["timsTOF", "QTOF"],
            "adduct": ["[M-H]-", "[M-H]-"],
            "precursor_mz": [287.22278, 115.07645],
            "ms2_mzs": [[71.05, 143.108, 287.222], [57.03, 71.05, 115.076]],
            "ms2_normalized_intensities": [[0.5, 1.0, 0.3], [0.6, 1.0, 0.4]],
            "high_res": [True, True],
            "admissible": [True, True],
            "is_dimer": [True, False],
        }
    ).write_parquet(extra_pq)

    lib = c1_gate.LibraryIndex(tr, extra_ms2_parquets=[extra_pq])
    refs_mono = lib.candidates(144.11503, -1, False, precursor_mz=143.10775)
    assert len(refs_mono) == 0
    refs_dimer = lib.candidates(144.11503, -1, True, precursor_mz=287.22278)
    assert len(refs_dimer) == 1
    assert lib.ik14[int(refs_dimer[0])] == "DDDDDDDDDDDDDD"

    ext_smiles: dict[str, str] = {}
    _, _, elen, _, _, _, _, ekey, _ = analog_engine._load_extra_ms2_parquet(
        extra_pq, {}, 4, ext_smiles
    )
    assert len(elen) == 1
    assert str(ekey[0]) == "EEEEEEEEEEEEEE"


def test_catalogue_pubchem_charged_and_memmap_ext_fp(tmp_path: Path) -> None:
    assert "pubchem_charged" in catalogue.STRUCTURE_DB_EXT_SOURCES
    assert not catalogue.is_spectral_lib_ext_source("pubchem_charged")
    assert catalogue.is_spectral_lib_ext_source("open_ext_v4")

    store_dir = tmp_path / "store"
    cat_dir = tmp_path / "cat"
    store_dir.mkdir()
    cat_dir.mkdir()
    (store_dir / "meta.json").write_text(json.dumps({"build": "b1", "rows": 2}))
    np.save(store_dir / "fp.npy", np.zeros((2, 32), dtype=np.uint64))
    np.save(store_dir / "ident.npy", np.arange(2, dtype=np.int64))
    np.save(store_dir / "group_off.npy", np.array([0, 2], dtype=np.int64))
    np.save(store_dir / "group_mass.npy", np.array([100.0], dtype=np.float64))
    np.save(store_dir / "group_formula.npy", np.zeros((1, 16), dtype=np.int16))

    (cat_dir / "manifest.json").write_text(
        json.dumps({"store_build": "b1", "store_rows": 2, "extension_rows": 3})
    )
    np.save(cat_dir / "prior.npy", np.zeros((5, len(catalogue.PRIOR)), dtype=np.float16))
    np.save(cat_dir / "ext_fp.npy", np.ones((3, 32), dtype=np.uint64))
    np.save(cat_dir / "ext_formula.npy", np.zeros((3, 16), dtype=np.int16))
    np.save(cat_dir / "ext_mass.npy", np.array([101.0, 202.0, 303.0], dtype=np.float64))
    np.save(cat_dir / "ext_ok.npy", np.ones(3, dtype=np.bool_))

    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir)
    assert isinstance(cat.ext_fp, np.memmap)
    assert cat.ext_fp.shape == (3, 32)
    assert int(cat.ext_fp[1, 0]) == 1
