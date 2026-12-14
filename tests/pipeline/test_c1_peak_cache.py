from __future__ import annotations

import ast
import importlib.util
import io
import tokenize
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest
import torch

from casmi.core.chem import ELECTRON
from casmi.pipeline.crossfit import c1_gate, inference
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = REPO_ROOT / "scripts/crossfit/eval_unified_bundle.py"


def _load_eval_mod():
    spec = importlib.util.spec_from_file_location("eval_unified_bundle_perf_test", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_multi_rg_library(tmp_path: Path) -> tuple[Path, Path, Path]:
    train_p = tmp_path / "train.parquet"
    df_rg0 = pl.DataFrame(
        {
            "inchikey14": ["KEYAAA00000001", "KEYBBB00000002", "KEYCCC00000003"],
            "normalized_smiles": ["CCO", "CCC", "CC(=O)O"],
            "molecular_formula": ["C2H6O", "C3H8", "C2H4O2"],
            "precursor_mz": [47.04914, 45.06988, 59.01385],
            "ionization_mode": ["positive", "positive", "negative"],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
            "ms2_mzs": [
                [19.018, 29.038, 45.033],
                [27.023, 29.038, 43.054],
                [41.003, 43.018, 59.013],
            ],
            "ms2_normalized_intensities": [
                [0.2, 0.5, 1.0],
                [0.3, 0.7, 1.0],
                [0.25, 0.6, 1.0],
            ],
        }
    )
    df_rg1 = pl.DataFrame(
        {
            "inchikey14": ["KEYDDD00000004", "KEYEEE00000005", "KEYFFF00000006"],
            "normalized_smiles": ["CCCO", "CCCC", "CO"],
            "molecular_formula": ["C3H8O", "C4H10", "CH4O"],
            "precursor_mz": [61.06479, 59.08553, 31.01894],
            "ionization_mode": ["positive", "positive", "negative"],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
            "ms2_mzs": [
                [31.018, 43.054, 61.064],
                [29.038, 43.054, 57.069],
                [15.023, 29.002],
            ],
            "ms2_normalized_intensities": [
                [0.2, 0.8, 1.0],
                [0.4, 0.9, 1.0],
                [0.5, 1.0],
            ],
        }
    )
    tbl0 = df_rg0.to_arrow()
    tbl1 = df_rg1.to_arrow()
    with pq.ParquetWriter(train_p, tbl0.schema) as writer:
        writer.write_table(tbl0)
        writer.write_table(tbl1)
    assert pq.ParquetFile(train_p).num_row_groups == 2

    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    pl.DataFrame(
        {
            "mol_id": [10, 11],
            "adduct": ["[M+H]+", "[M-H]-"],
            "precursor_mz": [47.04914, 59.01385],
            "mode": ["positive", "negative"],
            "high_res": [True, True],
            "mz": [[19.018, 29.038, 45.033], [41.003, 43.018]],
            "intensity": [[0.2, 0.5, 1.0], [0.3, 1.0]],
        }
    ).write_parquet(ext_dir / "spectra.parquet")
    pl.DataFrame(
        {
            "mol_id": [10, 11],
            "key": ["KEYEXT00000001", "KEYEXT00000002"],
            "smiles": ["CCO", "CC(=O)O"],
            "mass": [46.04186, 60.02113],
            "train_ik14s": [["KEYAAA00000001"], ["KEYCCC00000003"]],
        }
    ).write_parquet(ext_dir / "structures.parquet")

    extra_p = tmp_path / "extra_ms2.parquet"
    pl.DataFrame(
        {
            "normalized_smiles": ["CCCO"],
            "metric_key": ["KEYMB000000001"],
            "inchikey14": ["KEYDDD00000004"],
            "precursor_mz": [61.06479],
            "mass": [60.05751],
            "adduct": ["[M+H]+"],
            "ionization_mode": ["positive"],
            "ms2_mzs": [[31.018, 43.054, 61.064]],
            "ms2_normalized_intensities": [[0.2, 0.8, 1.0]],
        }
    ).write_parquet(extra_p)
    return train_p, ext_dir, extra_p


def _make_empty_cat():
    class _EmptyCat:
        n = 0
        x = 0
        ident = np.zeros(0, dtype=np.int64)
        ext_ok = np.zeros(0, dtype=np.bool_)

        def window(self, mass, ppm):
            del mass, ppm
            z = np.zeros(1, dtype=np.int64)
            return z, z, z, z

    return _EmptyCat()


def _make_fake_cf_model():
    class _FakeCFModel(torch.nn.Module):
        def query(self, spectra, scans_t, mass_t, dom_t):
            del spectra, scans_t, mass_t, dom_t
            return torch.zeros((1, 4)), None, None

    return _FakeCFModel()


def _make_c1_gate() -> c1_gate.C1Gate:
    n_f = len(c1_gate.FEATURE_NAMES_V3)
    return c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES_V3,
        mean=(0.0,) * n_f,
        spread=(1.0,) * n_f,
        weight=(1.0,) + (0.0,) * (n_f - 1),
        bias=0.0,
        schema_version=c1_gate.C1_GATE_SCHEMA_V3,
        rank_aware=True,
        min_s1=0.3,
    )


def test_arrow_row_group_extraction_parity_and_edge_cases(tmp_path: Path) -> None:
    p_clean = tmp_path / "clean.parquet"
    df_clean = pl.DataFrame(
        {
            "ms2_mzs": [[10.5, 20.25, 30.75], [], None, [40.0, 50.0]],
            "ms2_normalized_intensities": [[0.2, 1.0], [], [0.5], [0.1, 0.9, 0.5]],
        }
    )
    df_clean.write_parquet(p_clean)
    rows = np.array([0, 1, 2, 3], dtype=np.int64)

    out_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    out_store = c1_gate._PeakStore(4)
    c1_gate._read_parquet_rows(p_clean, rows, rows, "ms2_mzs", "ms2_normalized_intensities", out_dict)
    c1_gate._read_parquet_rows(p_clean, rows, rows, "ms2_mzs", "ms2_normalized_intensities", out_store)

    raw_df = pl.read_parquet(p_clean)
    for r in rows.tolist():
        a = raw_df["ms2_mzs"][r]
        b = raw_df["ms2_normalized_intensities"][r]
        ma = np.asarray(a.to_list() if a is not None else (), dtype=np.float32)
        ib = np.asarray(b.to_list() if b is not None else (), dtype=np.float32)
        k = min(len(ma), len(ib))
        assert np.array_equal(out_dict[r][0], ma[:k])
        assert np.array_equal(out_dict[r][1], ib[:k])
        assert np.array_equal(out_store[r][0], ma[:k])
        assert np.array_equal(out_store[r][1], ib[:k])
    assert len(out_store) == 4
    assert 0 in out_store and 99 not in out_store
    out_store.clear()
    assert len(out_store) == 0

    p_null_el = tmp_path / "null_el.parquet"
    pl.DataFrame(
        {
            "ms2_mzs": [[10.5, None, 30.75], [40.0]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0], [1.0]],
        }
    ).write_parquet(p_null_el)
    out_null = c1_gate._PeakStore(2)
    c1_gate._read_parquet_rows(
        p_null_el,
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        "ms2_mzs",
        "ms2_normalized_intensities",
        out_null,
    )
    assert np.array_equal(out_null[0][0], np.array([10.5, np.nan, 30.75], dtype=np.float32), equal_nan=True)
    assert np.array_equal(out_null[1][0], np.array([40.0], dtype=np.float32))


def test_peak_cache_one_pass_strict_masking_parity_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    train_p, ext_dir, extra_p = _write_multi_rg_library(tmp_path)
    lib = c1_gate.LibraryIndex(train_p, ext_lib_dir=ext_dir, extra_ms2_parquets=[extra_p])
    mod = _load_eval_mod()

    df_b0 = pl.DataFrame(
        {
            "molecule_id": ["q0_pos", "q0_neg"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "ionization_mode": ["positive", "negative"],
            "instrument_type": ["QTOF", "QTOF"],
            "precursor_mz": [47.04914, 59.01385],
            "collision_energy_ev": [20.0, 20.0],
            "ms2_mzs": [[19.018, 29.038, 45.033], [41.003, 43.018, 59.013]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0], [0.25, 0.6, 1.0]],
        }
    )
    df_b1 = pl.DataFrame(
        {
            "molecule_id": ["q1_pos", "q1_neg"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "ionization_mode": ["positive", "negative"],
            "instrument_type": ["Orbitrap", "Orbitrap"],
            "precursor_mz": [61.06479, 31.01894],
            "collision_energy_ev": [20.0, 20.0],
            "ms2_mzs": [[31.018, 43.054, 61.064], [15.023, 29.002]],
            "ms2_normalized_intensities": [[0.2, 0.8, 1.0], [0.5, 1.0]],
        }
    )
    mask_b0_cls = inference.ReferenceMask(removed_rows=np.array([1], dtype=np.int64), removed_keys={"KEYBBB00000002"})
    mask_b0_all = inference.ReferenceMask(
        removed_rows=np.array([0, 2], dtype=np.int64),
        removed_keys={"KEYAAA00000001", "KEYEXT00000001", "KEYCCC00000003", "KEYEXT00000002"},
    )
    mask_b1 = inference.ReferenceMask(
        removed_rows=np.array([4], dtype=np.int64),
        per_mol_removed_keys={"q1_pos": {"KEYMB000000001"}},
    )

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=False,
        use_c1_gate=True,
        use_c1_extlib=True,
        use_analog=False,
        use_c3=False,
        c3_mode="off",
        hidden_electron_shift="auto",
        alpha_prior=0.0,
    )
    assets = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=_make_empty_cat(),
        store_smi=None,
        ext_smi=[],
        crossfit_model=_make_fake_cf_model(),
        adduct_vocab={"[M+H]+": 0, "[M-H]-": 1},
        c1_gate_model=_make_c1_gate(),
        c1_lib=lib,
        has_c1_extlib=True,
    )

    ref_b0_cls = inference.predict_dataframe(df_b0, assets, cfg, mask=mask_b0_cls, strict=True, return_intermediates=True)
    ref_b0_all = inference.predict_dataframe(df_b0, assets, cfg, mask=mask_b0_all, strict=True, return_intermediates=True)
    ref_b1 = inference.predict_dataframe(df_b1, assets, cfg, mask=mask_b1, strict=True, return_intermediates=True)
    assert lib.has_peak_cache is False

    rg_reads = 0
    orig_read_rg = pq.ParquetFile.read_row_group

    def _spy_read_rg(self, i, *args, **kwargs):
        nonlocal rg_reads
        rg_reads += 1
        return orig_read_rg(self, i, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _spy_read_rg)

    batch_groups = [
        [(0, df_b0, mask_b0_cls), (1, df_b1, mask_b1)],
        [(0, df_b0, mask_b0_all), (1, df_b1, mask_b1)],
    ]
    with mod._c1_prefetch_context(batch_groups, assets, cfg):
        assert lib.has_peak_cache is True
        reads_after_prefetch = rg_reads
        assert reads_after_prefetch == 4

        got_b0_cls = inference.predict_dataframe(df_b0, assets, cfg, mask=mask_b0_cls, strict=True, return_intermediates=True)
        got_b0_all = inference.predict_dataframe(df_b0, assets, cfg, mask=mask_b0_all, strict=True, return_intermediates=True)
        got_b1 = inference.predict_dataframe(df_b1, assets, cfg, mask=mask_b1, strict=True, return_intermediates=True)
        rk_cls, rs_cls, _ = mod.predict_batches(batch_groups[0], assets, cfg, strict=True)
        rk_all, rs_all, _ = mod.predict_batches(batch_groups[1], assets, cfg, strict=True)
        assert rg_reads == reads_after_prefetch

    assert lib.has_peak_cache is False
    assert lib._peaks_cache is None
    assert lib._clean_cache is None

    for ref_r, got_r in ((ref_b0_cls, got_b0_cls), (ref_b0_all, got_b0_all), (ref_b1, got_b1)):
        assert got_r.ranked_keys == ref_r.ranked_keys
        assert got_r.ranked_smiles == ref_r.ranked_smiles
        assert got_r.intermediates == ref_r.intermediates

    assert got_b0_cls.intermediates["q0_pos"]["c1_hits"]
    assert got_b0_all.intermediates["q0_pos"]["c1_hits"] == []
    assert got_b0_all.intermediates["q0_neg"]["c1_hits"] == []
    q1_hit_keys = [h["key"] for h in got_b1.intermediates["q1_pos"]["c1_hits"]]
    assert "KEYMB000000001" not in q1_hit_keys
    assert rk_cls["q0_pos"] == ref_b0_cls.ranked_keys["q0_pos"]
    assert rk_all["q0_pos"] == ref_b0_all.ranked_keys["q0_pos"]
    assert rs_cls["q1_pos"] == ref_b1.ranked_smiles["q1_pos"]
    assert rs_all["q1_neg"] == ref_b1.ranked_smiles["q1_neg"]

    with pytest.raises(RuntimeError, match="boom"):
        with lib.peak_cache(prefetch_rows={0, 1}):
            assert lib.has_peak_cache is True
            raise RuntimeError("boom")
    assert lib.has_peak_cache is False
    assert lib._peaks_cache is None
    assert lib._clean_cache is None


def test_kaggle_single_call_zero_cache_overhead_and_single_pass(tmp_path: Path, monkeypatch) -> None:
    train_p, ext_dir, extra_p = _write_multi_rg_library(tmp_path)
    lib = c1_gate.LibraryIndex(train_p, ext_lib_dir=ext_dir, extra_ms2_parquets=[extra_p])
    df_mixed = pl.DataFrame(
        {
            "molecule_id": ["m_pos", "m_neg"],
            "adduct": ["[M+H]+", "[M-H]-"],
            "ionization_mode": ["positive", "negative"],
            "instrument_type": ["QTOF", "QTOF"],
            "precursor_mz": [47.04914 + ELECTRON, 31.01894],
            "collision_energy_ev": [20.0, 20.0],
            "ms2_mzs": [[19.018, 29.038, 45.033], [15.023, 29.002]],
            "ms2_normalized_intensities": [[0.2, 0.5, 1.0], [0.5, 1.0]],
        }
    )
    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=False,
        use_c1_gate=True,
        use_c1_extlib=True,
        use_analog=False,
        use_c3=False,
        c3_mode="off",
        hidden_electron_shift="auto",
        alpha_prior=0.0,
    )
    assets = inference.InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="crossfit",
        cat=_make_empty_cat(),
        store_smi=None,
        ext_smi=[],
        crossfit_model=_make_fake_cf_model(),
        adduct_vocab={"[M+H]+": 0, "[M-H]-": 1},
        c1_gate_model=_make_c1_gate(),
        c1_lib=lib,
        has_c1_extlib=True,
    )

    rg_reads = 0
    orig_read_rg = pq.ParquetFile.read_row_group

    def _spy_read_rg(self, i, *args, **kwargs):
        nonlocal rg_reads
        rg_reads += 1
        return orig_read_rg(self, i, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _spy_read_rg)

    res = inference.predict_dataframe(df_mixed, assets, cfg, mask=None, strict=True, return_intermediates=True)
    assert lib.has_peak_cache is False
    assert lib._peaks_cache is None
    assert lib._clean_cache is None
    assert rg_reads == 3
    assert res.intermediates["m_pos"]["c1_hits"]
    assert res.intermediates["m_neg"]["c1_hits"]


def test_edited_files_zero_comments_and_zero_docstrings() -> None:
    files = (
        "src/casmi/pipeline/crossfit/c1_gate.py",
        "src/casmi/pipeline/crossfit/inference.py",
        "scripts/crossfit/eval_unified_bundle.py",
        "tests/pipeline/test_c1_peak_cache.py",
    )
    for rel in files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        comments = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.COMMENT]
        assert comments == [], f"comments found in {rel}: {comments[:3]}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node, clean=False) is None, f"docstring found in {rel}:{node.lineno}"
