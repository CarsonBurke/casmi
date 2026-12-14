from __future__ import annotations

import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem

from casmi.core.chem import ELECTRON, PROTON, metric_key
from casmi.core.data import corpus
from casmi.pipeline.crossfit import c1_gate, catalogue, scorer
from casmi.pipeline.crossfit.inference import (
    InferenceAssets,
    ReferenceMask,
    clean_ms2_peaks,
    parse_ce_list,
    parse_ce_stats,
    predict_dataframe,
    resolve_amp_dtype,
    resolve_electron_shift,
)
from casmi.pipeline.crossfit.pipeline_cfg import (
    PIPELINE_CONFIG_NAME,
    PIPELINE_CONFIG_SCHEMA,
    PipelineConfig,
)
from casmi.pipeline.crossfit.serve_unified import serve as unified_serve
from scripts.kaggle.stage_release import stage_release

ROOT = Path(__file__).resolve().parents[2]


def _load_submit():
    spec = importlib.util.spec_from_file_location("casmi_unified_submit_parity", ROOT / "kaggle/submit.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_static(static_root: Path) -> None:
    store = static_root / "casmi-isomers-index"
    cat = static_root / "crossfit/catalogue"
    store.mkdir(parents=True, exist_ok=True)
    cat.mkdir(parents=True, exist_ok=True)

    smis = [
        "CCO",
        "COC",
        "CCCO",
        "CC(C)O",
        "CCOC",
        "CCCCO",
        "CCC(C)O",
        "CC(C)CO",
    ]
    masses = np.array([46.041865, 60.057515, 74.073165], dtype=np.float64)
    group_off = np.array([0, 2, 5, 8], dtype=np.int64)
    rng = np.random.default_rng(42)
    fps = rng.integers(0, np.iinfo(np.uint64).max, size=(len(smis), 32), dtype=np.uint64)

    np.save(store / "fp.npy", fps)
    np.save(store / "ident.npy", np.arange(len(smis), dtype=np.uint64))
    np.save(store / "group_off.npy", group_off)
    np.save(store / "group_mass.npy", masses)
    np.save(store / "group_formula.npy", np.ones((3, 16), dtype=np.int16))
    raw = [s.encode("utf-8") for s in smis]
    offs = np.cumsum([0, *(len(x) for x in raw)], dtype=np.int64)
    np.save(store / "smiles_heap.npy", np.frombuffer(b"".join(raw), dtype=np.uint8))
    np.save(store / "smiles_off.npy", offs)
    (store / "meta.json").write_text(json.dumps({"build": "synthetic-parity-1", "rows": len(smis)}), encoding="utf-8")

    np.save(cat / "prior.npy", np.zeros((len(smis), len(catalogue.PRIOR)), dtype=np.float16))
    np.save(cat / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(cat / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(cat / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(cat / "ext_ok.npy", np.zeros((0,), dtype=bool))
    pl.DataFrame(
        {"metric_key": [], "ik14": [], "smiles": [], "formula": [], "charge": [], "primary_source": []},
        schema={
            "metric_key": pl.String,
            "ik14": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "charge": pl.Int64,
            "primary_source": pl.String,
        },
    ).write_parquet(cat / "ext.parquet")
    (cat / "manifest.json").write_text(
        json.dumps(
            {
                "store_build": "synthetic-parity-1",
                "store_rows": len(smis),
                "extension_rows": 0,
                "prior": list(catalogue.PRIOR),
            }
        ),
        encoding="utf-8",
    )


def _write_tiny_scorer(path: Path, *, include_prior: bool = True) -> None:
    torch.manual_seed(123)
    cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    model = scorer.Scorer(cfg)
    payload = {
        "config": model.describe(),
        "model": model.state_dict(),
        "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
        "prior_names": list(catalogue.PRIOR),
    }
    if include_prior:
        prior = scorer.Prior(len(catalogue.PRIOR))
        payload["prior"] = prior.state_dict()
    torch.save(payload, path)


def _write_edge_case_test_and_sample(base: Path) -> tuple[Path, Path]:
    rows = []
    pmz_46 = 46.041865 + PROTON
    pmz_60 = 60.057515 + PROTON
    pmz_74 = 74.073165 + PROTON

    for s_i in range(9):
        rows.append(
            {
                "molecule_id": "M_MULTI9",
                "precursor_mz": pmz_46,
                "adduct": "[M+H]+",
                "ms2_mzs": [-5.0, 0.0, 15.0 + s_i, 31.02, 45.03, pmz_46 + 10.0],
                "ms2_normalized_intensities": [0.9, 0.5, 0.2, 0.4, 1.0, 0.8],
                "collision_energy_ev": "20;40;60 eV" if s_i % 2 == 0 else None,
                "instrument_type": "timsTOF",
            }
        )
    rows.append(
        {
            "molecule_id": "M_ORBI",
            "precursor_mz": pmz_60,
            "adduct": "[M+H]+",
            "ms2_mzs": [29.01, 43.02, 59.05, pmz_60 + 5.0],
            "ms2_normalized_intensities": [0.3, 0.8, 1.0, 0.9],
            "collision_energy_ev": "30 eV",
            "instrument_type": "Orbitrap",
        }
    )
    rows.append(
        {
            "molecule_id": "M_QTOF",
            "precursor_mz": pmz_74,
            "adduct": "[M+H]+",
            "ms2_mzs": [41.04, 57.07, 73.06],
            "ms2_normalized_intensities": [0.2, 0.7, 1.0],
            "collision_energy_ev": "10-20-40 eV",
            "instrument_type": "Q-TOF",
        }
    )
    rows.append(
        {
            "molecule_id": "M_ABOVE_FALLBACK",
            "precursor_mz": pmz_60,
            "adduct": "[M+H]+",
            "ms2_mzs": [pmz_60 + 4.0, pmz_60 + 8.0],
            "ms2_normalized_intensities": [0.5, 1.0],
            "collision_energy_ev": None,
            "instrument_type": "ITFT",
        }
    )

    test_p = base / "test.parquet"
    pl.DataFrame(rows).write_parquet(test_p)
    sample_p = base / "sample_submission.csv"
    with sample_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["molecule_id", "smiles"])
        for mid in ("M_QTOF", "M_MULTI9", "M_ABOVE_FALLBACK", "M_ORBI"):
            w.writerow([mid, "CCO"])
    return test_p, sample_p


def _read_csv_map(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["molecule_id", "smiles"]
    for mid, smi_str in rows[1:]:
        out[mid] = smi_str.split(";")
    return out


def _write_synthetic_train_lib(path: Path) -> dict[str, str]:
    entries = {
        "ethanol": ("CCO", "C2H6O", 46.041865, [29.01, 31.02, 45.03], [0.3, 0.7, 1.0], None),
        "dme": ("COC", "C2H6O", 46.041865, [15.02, 29.01, 45.03], [0.5, 0.6, 1.0], None),
        "propanol": ("CCCO", "C3H8O", 60.057515, [29.01, 31.02, 43.02, 59.05], [0.3, 0.7, 0.8, 1.0], None),
        "isopropanol": ("CC(C)O", "C3H8O", 60.057515, [29.01, 31.02, 43.02, 59.05], [0.25, 0.65, 0.9, 1.0], None),
        "methylethyl": ("CCOC", "C3H8O", 60.057515, [29.01, 31.02, 43.02, 59.05], [0.2, 0.6, 0.7, 1.0], None),
        "butanol": ("CCCCO", "C4H10O", 74.073165, [29.01, 31.02, 41.04, 57.07, 73.06], [0.2, 0.6, 0.5, 0.8, 1.0], None),
        "enol_acac": (
            "CC(O)=CC(=O)C",
            "C5H8O2",
            100.052430,
            [43.02, 58.04, 69.03, 85.03, 101.06],
            [0.3, 0.5, 0.8, 0.9, 1.0],
            Chem.MolToInchiKey(Chem.MolFromSmiles("CC(O)=CC(=O)C"))[:14],
        ),
    }
    keys: dict[str, str] = {}
    rows = []
    for name, (smi, form, mass, mzs, its, raw_ik) in entries.items():
        mk = metric_key(smi)
        assert mk is not None
        keys[name] = mk
        rows.append(
            {
                "inchikey14": raw_ik or mk,
                "normalized_smiles": smi,
                "molecular_formula": form,
                "precursor_mz": mass + PROTON,
                "ionization_mode": "positive",
                "adduct": "[M+H]+",
                "instrument_type": "timsTOF",
                "collision_energy_ev": 20.0,
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": its,
            }
        )
    pl.DataFrame(rows).write_parquet(path)
    return keys


def _write_synthetic_c1_gate(path: Path) -> None:
    gate = c1_gate.C1Gate(
        feature_names=c1_gate.FEATURE_NAMES,
        mean=(0.5, 0.1, 0.5, 1.0, 0.5, 0.1, 0.5),
        spread=(0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5),
        weight=(2.5, 1.0, 1.5, 0.5, 0.3, -0.5, -0.3),
        bias=1.0,
        min_s1=0.30,
        neural_temp=0.5,
        absent_floor=0.10,
    )
    gate.save(path)


def test_eval_serve_exact_parity_single_and_sharded(tmp_path):
    submit = _load_submit()
    input_root = tmp_path / "input"
    _build_synthetic_static(input_root)
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)
    cfg = PipelineConfig(stage1_kind="crossfit", max_scans=7, max_peaks=96, above_precursor_da=2.0, chunk_size=2)
    cfg_path = tmp_path / PIPELINE_CONFIG_NAME
    cfg.save(cfg_path)

    bundle = input_root / "releases/unified-parity"
    stage_release(
        out_dir=bundle,
        name="unified-parity",
        entrypoint="casmi.pipeline.crossfit.serve_unified",
        artifacts={"scorer.pt": ckpt, PIPELINE_CONFIG_NAME: cfg_path},
        serve_args=["--device", "cpu"],
        commit_smoke_n=2,
        repo=ROOT,
        live_tree=True,
    )
    test_p, sample_p = _write_edge_case_test_and_sample(tmp_path)

    df = pl.read_parquet(test_p)
    assets = InferenceAssets.load(bundle, input_root, cfg, device_name="cpu", strict=True)
    direct = predict_dataframe(df, assets, cfg, mask=None, strict=True)

    out_1 = tmp_path / "sub_1shard.csv"
    rep_1 = submit.run(
        input_root=input_root,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=out_1,
        work_dir=tmp_path / "work_1",
        full_rerun=True,
        gpus=0,
        shards=1,
    )
    out_2 = tmp_path / "sub_2shard.csv"
    rep_2 = submit.run(
        input_root=input_root,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=out_2,
        work_dir=tmp_path / "work_2",
        full_rerun=True,
        gpus=0,
        shards=2,
    )

    assert rep_1["shards"] == 1 and rep_1["total_fallbacks"] == 0
    assert rep_2["shards"] == 2 and rep_2["total_fallbacks"] == 0
    assert all("amp_dtype" in sr and "resolved_electron_shift" in sr for sr in rep_2["shard_reports"])

    map_1 = _read_csv_map(out_1)
    map_2 = _read_csv_map(out_2)
    assert set(direct.ranked_smiles.keys()) == set(map_1.keys()) == set(map_2.keys())
    for mid, smis_direct in direct.ranked_smiles.items():
        assert len(smis_direct) == 25
        assert map_1[mid] == smis_direct
        assert map_2[mid] == smis_direct
        keys_1 = [metric_key(s) or s for s in map_1[mid]]
        keys_2 = [metric_key(s) or s for s in map_2[mid]]
        assert keys_1 == direct.ranked_keys[mid]
        assert keys_2 == direct.ranked_keys[mid]


def test_reference_mask_isolation_and_empty_mask_parity(tmp_path):
    static = tmp_path / "static"
    _build_synthetic_static(static)
    train_p = static / "train.parquet"
    keys = _write_synthetic_train_lib(train_p)
    raw_en_ik = Chem.MolToInchiKey(Chem.MolFromSmiles("CC(O)=CC(=O)C"))[:14]
    assert raw_en_ik != keys["enol_acac"]

    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    _write_synthetic_c1_gate(bundle / "artifacts/c1_gate.json")

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_c1_gate=True,
        use_analog=True,
        w_an=4.0,
        c1_top_k=2,
        hidden_electron_shift="false",
    )
    cfg.save(bundle / "artifacts" / PIPELINE_CONFIG_NAME)

    df = pl.DataFrame(
        [
            {
                "molecule_id": "Q_ETH",
                "precursor_mz": 46.041865 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 45.03],
                "ms2_normalized_intensities": [0.3, 0.7, 1.0],
                "collision_energy_ev": 20.0,
                "instrument_type": "timsTOF",
            },
            {
                "molecule_id": "Q_PROP",
                "precursor_mz": 60.057515 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 43.02, 59.05],
                "ms2_normalized_intensities": [0.3, 0.7, 0.8, 1.0],
                "collision_energy_ev": 20.0,
                "instrument_type": "timsTOF",
            },
            {
                "molecule_id": "Q_BUT",
                "precursor_mz": 74.073165 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [29.01, 31.02, 41.04, 57.07, 73.06],
                "ms2_normalized_intensities": [0.2, 0.6, 0.5, 0.8, 1.0],
                "collision_energy_ev": 20.0,
                "instrument_type": "timsTOF",
            },
            {
                "molecule_id": "Q_TAUT",
                "precursor_mz": 100.052430 + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [43.02, 58.04, 69.03, 85.03, 101.06],
                "ms2_normalized_intensities": [0.3, 0.5, 0.8, 0.9, 1.0],
                "collision_energy_ev": 20.0,
                "instrument_type": "timsTOF",
            },
        ]
    )

    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)
    res_none = predict_dataframe(df, assets, cfg, mask=None, strict=True, return_intermediates=True)
    res_empty = predict_dataframe(df, assets, cfg, mask=ReferenceMask(), strict=True, return_intermediates=True)

    assert res_none.ranked_smiles == res_empty.ranked_smiles
    assert res_none.ranked_keys == res_empty.ranked_keys
    assert res_none.intermediates == res_empty.intermediates
    assert res_none.report["has_c1_gate"] is True
    assert res_none.report["has_analog"] is True
    assert res_none.intermediates is not None
    assert any(h["key"] == keys["ethanol"] for h in res_none.intermediates["Q_ETH"]["c1_hits"])
    assert any(h["key"] == keys["propanol"] for h in res_none.intermediates["Q_PROP"]["c1_hits"])
    assert any(h["key"] == keys["butanol"] for h in res_none.intermediates["Q_BUT"]["c1_hits"])
    assert any(h["key"] == keys["enol_acac"] for h in res_none.intermediates["Q_TAUT"]["c1_hits"])

    mask_other = ReferenceMask(per_mol_removed_keys={"Q_BUT": {keys["butanol"]}})
    res_other = predict_dataframe(df, assets, cfg, mask=mask_other, strict=True, return_intermediates=True)
    assert res_other.intermediates is not None
    assert res_other.intermediates["Q_PROP"]["c1_hits"] == res_none.intermediates["Q_PROP"]["c1_hits"]

    mask = ReferenceMask(
        removed_rows=np.array([0, -1, 9999], dtype=np.int64),
        removed_keys={keys["butanol"], keys["enol_acac"]},
        per_mol_removed_keys={"Q_PROP": {keys["propanol"]}},
    )
    res_masked = predict_dataframe(df, assets, cfg, mask=mask, strict=True, return_intermediates=True)
    assert res_masked.intermediates is not None

    for mid in ("Q_ETH", "Q_PROP", "Q_BUT", "Q_TAUT"):
        c1_ks = {h["key"] for h in res_masked.intermediates[mid]["c1_hits"]}
        an_ks = {nb["ref_metric_key"] for nb in res_masked.intermediates[mid]["analog_neighbors"]}
        assert keys["ethanol"] not in c1_ks and keys["ethanol"] not in an_ks
        assert keys["butanol"] not in c1_ks and keys["butanol"] not in an_ks
        assert keys["enol_acac"] not in c1_ks and keys["enol_acac"] not in an_ks

    prop_hits_list = res_masked.intermediates["Q_PROP"]["c1_hits"]
    assert len(prop_hits_list) == 2
    assert keys["propanol"] not in {h["key"] for h in prop_hits_list}
    assert prop_hits_list[0]["s2"] == pytest.approx(prop_hits_list[1]["s1"])
    assert prop_hits_list[0]["margin"] == pytest.approx(prop_hits_list[0]["s1"] - prop_hits_list[1]["s1"])
    assert prop_hits_list[0]["n_ge70"] == sum(1 for h in prop_hits_list if h["s1"] >= 0.70)

    prop_an = {nb["ref_metric_key"] for nb in res_masked.intermediates["Q_PROP"]["analog_neighbors"]}
    assert keys["propanol"] not in prop_an
    but_an = {nb["ref_metric_key"] for nb in res_masked.intermediates["Q_BUT"]["analog_neighbors"]}
    assert keys["propanol"] in but_an


def test_force_fp16_reported_and_honored(tmp_path, monkeypatch):
    monkeypatch.setenv("CASMI_FORCE_FP16", "1")
    assert resolve_amp_dtype("cuda") is torch.float16

    static = tmp_path / "static"
    _build_synthetic_static(static)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    cfg = PipelineConfig(stage1_kind="crossfit")
    cfg.save(bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    test_p, _ = _write_edge_case_test_and_sample(tmp_path)

    rep_p = tmp_path / "report.json"
    rep = unified_serve(bundle, static, test_p, tmp_path / "pred.csv", rep_p, strict=True, device_name="cpu")
    loaded_rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert loaded_rep == rep
    assert loaded_rep["amp_dtype"] == "float32"
    assert loaded_rep["force_fp16"] is True
    assert loaded_rep["has_isophys"] is False
    assert loaded_rep["has_c1_gate"] is False
    assert loaded_rep["has_analog"] is False
    assert loaded_rep["has_c3"] is False
    assert loaded_rep["resolved_electron_shift"] is False

    submit = _load_submit()
    mod_dir = tmp_path / "fake_amp_pkg"
    mod_dir.mkdir()
    (mod_dir / "fake_amp_serve.py").write_text(
        "\n".join(
            [
                "import argparse, csv, json",
                "from pathlib import Path",
                "import polars as pl",
                "ap = argparse.ArgumentParser()",
                "ap.add_argument('--bundle', type=Path, required=True)",
                "ap.add_argument('--static-root', type=Path, required=True)",
                "ap.add_argument('--test', type=Path, required=True)",
                "ap.add_argument('--out', type=Path, required=True)",
                "ap.add_argument('--report', type=Path, required=True)",
                "ap.add_argument('--strict', action='store_true')",
                "a = ap.parse_args()",
                "mids = list(dict.fromkeys(str(x) for x in pl.read_parquet(a.test)['molecule_id'].to_list()))",
                "with a.out.open('w', encoding='utf-8', newline='') as f:",
                "    w = csv.writer(f, lineterminator='\\n')",
                "    w.writerow(['molecule_id', 'smiles'])",
                "    for m in mids:",
                "        w.writerow([m, 'CCO'])",
                "dt = 'float16' if 'shard_0' in str(a.report) else 'bfloat16'",
                "a.report.write_text(json.dumps({'n_queries': len(mids), 'n_fallbacks': 0, 'amp_dtype': dt}), encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", f"{mod_dir}:{ROOT / 'src'}")
    inp = tmp_path / "inp_mismatch"
    inp.mkdir()
    b_mis = inp / "rel_mis"
    stage_release(
        out_dir=b_mis,
        name="amp-mismatch",
        entrypoint="fake_amp_serve",
        artifacts={},
        repo=ROOT,
        live_tree=True,
    )
    _, sample_p = _write_edge_case_test_and_sample(tmp_path)
    with pytest.raises(RuntimeError, match="inconsistent amp_dtype across shards"):
        submit.run(
            input_root=inp,
            bundle=b_mis,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=tmp_path / "mis.csv",
            work_dir=tmp_path / "work_mis",
            full_rerun=True,
            gpus=0,
            shards=2,
        )


def test_clean_ms2_peaks_and_ce_parity(tmp_path):
    raw_mz = np.array([150.5, -1.0, 0.0, 50.1, 200.0, np.nan, 75.2, 101.9, 102.5], dtype=np.float64)
    raw_it = np.array([0.8, 0.9, 0.7, 0.4, 10.0, 0.5, 0.0, 2.0, 5.0], dtype=np.float64)
    pmz = 100.0

    cmz, cit = clean_ms2_peaks(raw_mz, raw_it, pmz, max_peaks=96, above_precursor_da=2.0)
    off_c, mz_c, it_c = corpus._clean_peaks(
        np.array([0, len(raw_mz)], dtype=np.int64),
        raw_mz,
        raw_it,
        np.array([pmz], dtype=np.float64),
        96,
        2.0,
    )
    assert int(off_c[1]) == len(cmz) == 2
    assert np.allclose(cmz, mz_c)
    assert np.allclose(cit, it_c)
    assert np.all(np.diff(cmz) >= 0.0)
    assert cit.max() == pytest.approx(1.0)

    cmz_fb, cit_fb = clean_ms2_peaks([150.0, 120.0, -2.0], [2.0, 4.0, 10.0], 100.0, max_peaks=96, above_precursor_da=2.0)
    assert cmz_fb.tolist() == [120.0, 150.0]
    assert np.allclose(cit_fb, [1.0, 0.5])

    cmz_k, cit_k = clean_ms2_peaks([90.0, 30.0, 60.0, 10.0], [0.1, 0.9, 0.5, 0.8], 100.0, max_peaks=2)
    assert cmz_k.tolist() == [10.0, 30.0]
    assert np.allclose(cit_k, [0.8 / 0.9, 1.0])

    assert parse_ce_list(None) == []
    assert parse_ce_list(True) == []
    assert parse_ce_list(0.0) == []
    assert parse_ce_list(-15.0) == []
    assert parse_ce_list(float("nan")) == []
    assert parse_ce_list(float("inf")) == []
    assert parse_ce_list(25) == [25.0]
    assert parse_ce_list("20;40;60 eV") == [20.0, 40.0, 60.0]
    assert parse_ce_list("10-20-40 eV") == [10.0, 20.0, 40.0]
    assert parse_ce_list("20eV-40eV") == [20.0, 40.0]
    assert parse_ce_list("NCE30") == [30.0]
    assert parse_ce_list("-10; 0; 35.5 eV") == [35.5]
    assert parse_ce_list([10.0, None, -5.0, float("nan"), 30.0, "50 eV"]) == [10.0, 30.0, 50.0]

    assert parse_ce_stats(None) == (0.0, 0.0, 0.0, False)
    assert parse_ce_stats([0.0, -1.0, float("nan")]) == (0.0, 0.0, 0.0, False)
    assert parse_ce_stats("20;40;60 eV") == (20.0, 40.0, 60.0, True)
    assert parse_ce_stats(25.0) == (25.0, 25.0, 25.0, True)

    assert resolve_electron_shift("true", pl.DataFrame()) is True
    assert resolve_electron_shift("false", pl.DataFrame()) is False
    assert resolve_electron_shift("auto", pl.DataFrame(), c1_lib=None) is False
    with pytest.raises(ValueError, match="hidden_electron_shift"):
        resolve_electron_shift("maybe", pl.DataFrame())

    train_p = tmp_path / "train_shift.parquet"
    keys = _write_synthetic_train_lib(train_p)
    lib = c1_gate.LibraryIndex(train_p)
    base_rows = [
        ("S1", 46.041865, [29.01, 31.02, 45.03], [0.3, 0.7, 1.0]),
        ("S2", 46.041865, [15.02, 29.01, 45.03], [0.5, 0.6, 1.0]),
        ("S3", 60.057515, [29.01, 31.02, 43.02, 59.05], [0.3, 0.7, 0.8, 1.0]),
        ("S4", 74.073165, [29.01, 31.02, 41.04, 57.07, 73.06], [0.2, 0.6, 0.5, 0.8, 1.0]),
        ("S5", 100.052430, [43.02, 58.04, 69.03, 85.03, 101.06], [0.3, 0.5, 0.8, 0.9, 1.0]),
    ]
    df_unsh = pl.DataFrame(
        [
            {
                "molecule_id": mid,
                "precursor_mz": m + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": its,
            }
            for mid, m, mzs, its in base_rows
        ]
    )
    df_sh = pl.DataFrame(
        [
            {
                "molecule_id": mid,
                "precursor_mz": m + PROTON + ELECTRON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [x + ELECTRON for x in mzs],
                "ms2_normalized_intensities": its,
            }
            for mid, m, mzs, its in base_rows
        ]
    )
    assert resolve_electron_shift("auto", df_unsh, lib) is False
    assert resolve_electron_shift("auto", df_sh, lib) is True
    assert resolve_electron_shift("auto", df_sh, lib, removed_keys=set(keys.values())) is False


def test_pipeline_config_strict_fail_closed_and_edge_cases(tmp_path, monkeypatch):
    cfg = PipelineConfig(stage1_kind="crossfit", use_c1_gate=False, c1_top_k=10, c3_max_inject=8)
    cfg_p = tmp_path / PIPELINE_CONFIG_NAME
    cfg.save(cfg_p)
    assert PipelineConfig.load(cfg_p) == cfg
    assert PipelineConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError, match="schema"):
        PipelineConfig(schema="casmi.pipeline.v99")
    with pytest.raises(ValueError, match="stage1_kind"):
        PipelineConfig(stage1_kind="legacy")
    with pytest.raises(ValueError, match="c1_mode"):
        PipelineConfig(c1_mode="unknown")
    with pytest.raises(ValueError, match="hidden_electron_shift"):
        PipelineConfig(hidden_electron_shift="sometimes")
    for kwargs in (
        {"ppm": 0.0},
        {"max_scans": 0},
        {"max_peaks": 0},
        {"stage1_kind": "bag", "max_scans": 8},
        {"stage1_kind": "bag", "max_peaks": 97},
        {"above_precursor_da": -0.1},
        {"topk": 0},
        {"iso_pair_budget": 0},
        {"c1_top_k": 0},
        {"chunk_size": 0},
        {"c1_absent_floor": 1.5},
        {"c1_neural_temp": 0.0},
        {"w_bag": float("nan")},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**kwargs)
    with pytest.raises(ValueError, match="unknown PipelineConfig fields"):
        PipelineConfig.from_dict({"schema": PIPELINE_CONFIG_SCHEMA, "nonexistent_knob": 1})

    static = tmp_path / "static"
    _build_synthetic_static(static)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt", include_prior=False)
    test_p, _ = _write_edge_case_test_and_sample(tmp_path)

    with pytest.raises(FileNotFoundError, match=PIPELINE_CONFIG_NAME):
        unified_serve(bundle, static, test_p, tmp_path / "o.csv", tmp_path / "r.json", strict=True, device_name="cpu")

    with pytest.raises(ValueError, match="alpha_prior"):
        InferenceAssets.load(bundle, static, PipelineConfig(alpha_prior=0.5), device_name="cpu", strict=True)

    _write_tiny_scorer(bundle / "artifacts/scorer.pt", include_prior=True)
    for bad_cfg in (
        PipelineConfig(use_isophys=True),
        PipelineConfig(use_c1_gate=True),
        PipelineConfig(use_analog=True),
        PipelineConfig(use_c3=True),
    ):
        with pytest.raises(FileNotFoundError):
            InferenceAssets.load(bundle, static, bad_cfg, device_name="cpu", strict=True)

    c3_path = bundle / "artifacts/c3_candidates.json"
    c3_path.write_text(
        json.dumps(
            {
                "M_C3": [
                    {"smiles": "c1ccc2ccccc2c1", "s1": None, "cross": None, "iso": 5.0, "an": 0.5},
                    {"smiles": "c1ccc2cc3ccccc3cc2c1", "s1": 0.1, "cross": 0.0, "iso": 0.0, "an": 0.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    cfg_c3 = PipelineConfig(stage1_kind="crossfit", use_c3=True, c3_splice_score=4.0, c3_max_inject=4)
    assets_c3 = InferenceAssets.load(bundle, static, cfg_c3, device_name="cpu", strict=True)

    empty_res = predict_dataframe(pl.DataFrame(), assets_c3, cfg_c3, strict=True, return_intermediates=True)
    assert empty_res.ranked_smiles == {}
    assert empty_res.report["n_queries"] == 0
    assert empty_res.intermediates == {}

    edge_df = pl.DataFrame(
        [
            {
                "molecule_id": "M_C3",
                "precursor_mz": 60.057515 + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "M_BAD_PMZ",
                "precursor_mz": 0.0,
                "adduct": "[M+H]+",
                "ms2_mzs": None,
                "ms2_normalized_intensities": None,
            },
        ]
    )
    res_edge = predict_dataframe(edge_df, assets_c3, cfg_c3, strict=False, return_intermediates=True)
    assert res_edge.report["n_queries"] == 2
    assert res_edge.report["n_fallbacks"] == 1
    assert "c1ccc2ccccc2c1" in res_edge.ranked_smiles["M_C3"]
    assert "c1ccc2cc3ccccc3cc2c1" not in res_edge.ranked_smiles["M_C3"]
    assert res_edge.intermediates is not None
    assert set(res_edge.intermediates.keys()) == {"M_C3", "M_BAD_PMZ"}

    cfg_c3_zero = PipelineConfig(stage1_kind="crossfit", use_c3=True, c3_splice_score=0.0, c3_max_inject=0)
    assets_c3_zero = InferenceAssets.load(bundle, static, cfg_c3_zero, device_name="cpu", strict=True)
    res_zero = predict_dataframe(edge_df.head(1), assets_c3_zero, cfg_c3_zero, strict=True)
    assert "c1ccc2ccccc2c1" not in res_zero.ranked_smiles["M_C3"]

    monkeypatch.setenv("CASMI_DEADLINE_EPOCH", str(time.time() - 5.0))
    res_deg = predict_dataframe(edge_df.head(1), assets_c3, cfg_c3, strict=False, return_intermediates=True)
    assert res_deg.report["deadline_degraded_queries"] == 1
    assert res_deg.report["n_fallbacks"] == 0
    assert res_deg.intermediates is not None and res_deg.intermediates["M_C3"]["status"] == "deadline_degraded"


def test_w_cross_c3_splice_none_and_analog_extlib_offload(tmp_path, monkeypatch):
    default_cfg = PipelineConfig()
    assert default_cfg.w_cross == 1.0
    assert default_cfg.c3_splice_score is None
    assert default_cfg.use_analog_extlib is False
    assert default_cfg.analog_offload_coo is False

    for bad_kw in (
        {"w_cross": float("nan")},
        {"w_cross": True},
        {"c3_splice_score": float("inf")},
        {"c3_splice_score": False},
        {"use_analog_extlib": 1},
        {"use_analog": False, "use_analog_extlib": True},
        {"analog_offload_coo": "yes"},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**bad_kw)

    static = tmp_path / "static"
    _build_synthetic_static(static)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt", include_prior=True)

    c3_path = bundle / "artifacts/c3_candidates.json"
    c3_path.write_text(
        json.dumps(
            {
                "M_LOW": [
                    {"smiles": "c1ccc2ccccc2c1", "s1": -1.5, "cross": 0.0, "iso": 0.0, "an": 0.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    df_low = pl.DataFrame(
        [
            {
                "molecule_id": "M_LOW",
                "precursor_mz": 60.057515 + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [29.01, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
            }
        ]
    )
    cfg_none = PipelineConfig(stage1_kind="crossfit", use_c3=True, c3_splice_score=None, c3_max_inject=4)
    assets_none = InferenceAssets.load(bundle, static, cfg_none, device_name="cpu", strict=True)
    res_none = predict_dataframe(df_low, assets_none, cfg_none, strict=True)
    assert "c1ccc2ccccc2c1" in res_none.ranked_smiles["M_LOW"]

    cfg_cut = PipelineConfig(stage1_kind="crossfit", use_c3=True, c3_splice_score=4.0, c3_max_inject=4)
    res_cut = predict_dataframe(df_low, assets_none, cfg_cut, strict=True)
    assert "c1ccc2ccccc2c1" not in res_cut.ranked_smiles["M_LOW"]

    store_dir = static / "casmi-isomers-index"
    cat_dir = static / "crossfit/catalogue"
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=store_dir / "fp.npy")
    from casmi.pipeline.crossfit.serve import _load_smiles_lookup

    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)

    class _FakePool:
        def shutdown(self, wait: bool = True) -> None:
            return

    class _FakeEngine:
        def __init__(self, model, mols, spectra, device) -> None:
            self.pool = _FakePool()
            self.amp_dtype = torch.float32

    def _fake_score_queries(engine, cat_arg, scans, mass, **kwargs):
        return (
            [np.array([2, 3, 4], dtype=np.int64)],
            [np.array([1.0, 0.9, 0.2], dtype=np.float64)],
            [np.array([0.0, 0.1, 2.0], dtype=np.float64)],
            [np.array([0.0, 0.0, 0.0], dtype=np.float64)],
        )

    from casmi.models.inverse.bag import serve as bag_serve

    monkeypatch.setattr(bag_serve, "ServeEngine", _FakeEngine)
    monkeypatch.setattr(bag_serve, "score_queries", _fake_score_queries)
    bag_assets = InferenceAssets(
        device=torch.device("cpu"),
        stage1_kind="bag",
        cat=cat,
        store_smi=store_smi,
        ext_smi=ext_smi,
        bag_model=object(),
        bag_adduct_names=["[M+H]+", "[M-H]-"],
        bag_mols=object(),
    )
    res_w0 = predict_dataframe(df_low, bag_assets, PipelineConfig(stage1_kind="bag", w_cross=0.0), strict=True)
    res_w2 = predict_dataframe(df_low, bag_assets, PipelineConfig(stage1_kind="bag", w_cross=2.0), strict=True)
    assert res_w0.ranked_smiles["M_LOW"][0] == "CCCO"
    assert res_w2.ranked_smiles["M_LOW"][0] == "CCOC"

    train_p = static / "train.parquet"
    _write_synthetic_train_lib(train_p)
    cfg_ext = PipelineConfig(stage1_kind="crossfit", use_analog=True, use_analog_extlib=True, hidden_electron_shift="false")
    with pytest.raises(FileNotFoundError, match="use_analog_extlib"):
        InferenceAssets.load(bundle, static, cfg_ext, device_name="cpu", strict=True)

    unrelated_sp = static / "other/spectra.parquet"
    unrelated_sp.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"foo": [1]}).write_parquet(unrelated_sp)
    with pytest.raises(FileNotFoundError, match="use_analog_extlib"):
        InferenceAssets.load(bundle, static, cfg_ext, device_name="cpu", strict=True)

    gnps_dir = static / "extlib_gnps"
    gnps_dir.mkdir(parents=True, exist_ok=True)
    ext_smi_val = "CC(=O)OC"
    ext_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(ext_smi_val))[:14]
    pl.DataFrame(
        [
            {
                "inchikey14": ext_ik14,
                "normalized_smiles": ext_smi_val,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "precursor_mz": 74.036779 + PROTON,
            }
        ]
    ).write_parquet(gnps_dir / "ext_meta.parquet")
    np.save(gnps_dir / "ext_mz.npy", np.array([[15.02, 43.02, 59.01, 0.0]], dtype=np.float32))
    np.save(gnps_dir / "ext_in.npy", np.array([[0.3, 1.0, 0.7, 0.0]], dtype=np.float32))

    mb_dir = static / "massbank"
    mb_dir.mkdir(parents=True, exist_ok=True)
    mb_smi_val = "CCC(=O)O"
    mb_ik_full = Chem.MolToInchiKey(Chem.MolFromSmiles(mb_smi_val))
    pl.DataFrame(
        [
            {
                "inchikey": mb_ik_full,
                "smiles": mb_smi_val,
                "precursor_mz": 74.036779 + PROTON,
                "exact_mass": 74.036779,
                "adduct": "[M+H]+",
                "ion_mode": "POSITIVE",
                "ms_type": "MS2",
                "instrument_type": "Q-TOF",
                "collision_energy": "20 eV",
                "num_peaks": 3,
                "mzs": [29.04, 45.03, 57.03],
                "intensities": [0.4, 0.8, 1.0],
            }
        ]
    ).write_parquet(mb_dir / "ext_massbank.parquet")

    from casmi.pipeline.crossfit import analog_engine

    seen_kwargs: dict[str, object] = {}
    orig_analog_cls = analog_engine.AnalogIndex

    def _spy_analog(tp, **kw):
        seen_kwargs.update(kw)
        return orig_analog_cls(tp, **kw)

    monkeypatch.setattr(analog_engine, "AnalogIndex", _spy_analog)
    cfg_ext_off = PipelineConfig(
        stage1_kind="crossfit",
        use_analog=True,
        use_analog_extlib=True,
        analog_offload_coo=True,
        hidden_electron_shift="false",
    )
    assets_ext = InferenceAssets.load(bundle, static, cfg_ext_off, device_name="cpu", strict=True)
    assert assets_ext.has_analog_extlib is True
    assert seen_kwargs["offload_coo"] is True
    assert seen_kwargs["ext_gnps_dir"] == gnps_dir
    assert seen_kwargs["ext_mb_path"] == mb_dir / "ext_massbank.parquet"
    assert assets_ext.analog_index is not None
    assert metric_key(ext_smi_val) in assets_ext.analog_index.ext_smiles
    assert metric_key(mb_smi_val) in assets_ext.analog_index.ext_smiles

    res_ext = predict_dataframe(df_low, assets_ext, cfg_ext_off, strict=True)
    assert res_ext.report["has_analog"] is True
    assert res_ext.report["has_analog_extlib"] is True

    assets_no_ext = InferenceAssets(
        device=assets_ext.device,
        stage1_kind=assets_ext.stage1_kind,
        cat=assets_ext.cat,
        store_smi=assets_ext.store_smi,
        ext_smi=assets_ext.ext_smi,
        crossfit_model=assets_ext.crossfit_model,
        crossfit_prior=assets_ext.crossfit_prior,
        adduct_vocab=assets_ext.adduct_vocab,
        analog_index=assets_ext.analog_index,
        has_analog_extlib=False,
    )
    with pytest.raises(ValueError, match="has_analog_extlib"):
        predict_dataframe(df_low, assets_no_ext, cfg_ext_off, strict=True)

    empty_mb_static = tmp_path / "static_empty_mb"
    _build_synthetic_static(empty_mb_static)
    _write_synthetic_train_lib(empty_mb_static / "train.parquet")
    pl.DataFrame(
        [
            {
                "inchikey": mb_ik_full,
                "smiles": mb_smi_val,
                "precursor_mz": 74.036779 + PROTON,
                "exact_mass": 74.036779,
                "adduct": "[M+H]+",
                "ion_mode": "POSITIVE",
                "ms_type": "MS1",
                "instrument_type": "Q-TOF",
                "collision_energy": "20 eV",
                "num_peaks": 3,
                "mzs": [29.04, 45.03, 57.03],
                "intensities": [0.4, 0.8, 1.0],
            }
        ]
    ).write_parquet(empty_mb_static / "ext_massbank.parquet")
    with pytest.raises(ValueError, match="0 valid spectra"):
        InferenceAssets.load(bundle, empty_mb_static, cfg_ext, device_name="cpu", strict=True)


def test_resolved_electron_shift_full_invariance_and_adduct_aliases(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from casmi.core.chem import normalize_adduct_alias, parse_adduct
    from casmi.pipeline.crossfit import perturb
    from casmi.pipeline.crossfit.inference import _pack_bag_scans, _pack_crossfit_scans

    assert normalize_adduct_alias("[M+FA-H]-") == "[M+CH2O2-H]-"
    assert normalize_adduct_alias("[M+2FA-H]-") == "[M+2CH2O2-H]-"
    assert normalize_adduct_alias("[M+HAc-H]-") == "[M+C2H4O2-H]-"
    assert normalize_adduct_alias("[M+ACN+H]+") == "[M+C2H4N]+"
    assert normalize_adduct_alias("[M+2ACN+H]+") == "[M+2C2H3N+H]+"
    assert normalize_adduct_alias("M+H") == "[M+H]+"
    assert normalize_adduct_alias("M-H") == "[M-H]-"
    assert normalize_adduct_alias("M+2H2+") == "[M+2H]2+"
    assert normalize_adduct_alias("M-2H2-") == "[M-2H]2-"
    assert normalize_adduct_alias("M+H+Na2+") == "[M+H+Na]2+"
    assert normalize_adduct_alias("M+NH42+") == "M+NH42+"
    assert parse_adduct(normalize_adduct_alias("M+NH42+")) is None
    assert normalize_adduct_alias("foo") == "foo"
    assert parse_adduct("foo") is None
    assert parse_adduct(normalize_adduct_alias("[M+FA-H]-")) is not None
    assert parse_adduct(normalize_adduct_alias("[M+2FA-H]-")) is not None

    m_fa = 100.0
    pmz_fa = parse_adduct("[M+CH2O2-H]-").ion_mz(m_fa)
    df_alias = pl.DataFrame(
        [
            {
                "molecule_id": "A0",
                "precursor_mz": pmz_fa,
                "adduct": "[M+FA-H]-",
                "ionization_mode": "negative",
                "ms2_mzs": [50.0, 99.0],
                "ms2_normalized_intensities": [0.5, 1.0],
            },
            {
                "molecule_id": "A1",
                "precursor_mz": 60.057515 + PROTON,
                "adduct": "M+H",
                "ionization_mode": None,
                "ms2_mzs": [43.02, 59.05],
                "ms2_normalized_intensities": [0.8, 1.0],
            },
            {
                "molecule_id": "A2",
                "precursor_mz": 60.057515 - PROTON,
                "adduct": None,
                "ionization_mode": "negative",
                "ms2_mzs": [43.02, 59.05],
                "ms2_normalized_intensities": [0.8, 1.0],
            },
        ]
    )
    packed_cf, neut_cf = _pack_crossfit_scans(
        df_alias,
        {"[M+H]+": 6, "[M-H]-": 19, "[M+CH2O2-H]-": 12},
        max_peaks=32,
        above_precursor_da=2.5,
    )
    assert packed_cf["adduct"].tolist() == [12, 6, 19]
    assert neut_cf[0] == pytest.approx(m_fa, abs=1e-6)
    assert neut_cf[1] == pytest.approx(60.057515, abs=1e-6)
    assert neut_cf[2] == pytest.approx(60.057515, abs=1e-6)

    spec_bag, neut_bag = _pack_bag_scans(
        df_alias,
        ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-"],
        max_peaks=32,
        above_precursor_da=2.5,
    )
    assert spec_bag.adduct.tolist() == [2, 0, 1]
    assert spec_bag.positive.tolist() == [False, True, False]
    assert neut_bag[0] == pytest.approx(m_fa, abs=1e-6)
    assert neut_bag[1] == pytest.approx(60.057515, abs=1e-6)
    assert neut_bag[2] == pytest.approx(60.057515, abs=1e-6)

    static = tmp_path / "static"
    _build_synthetic_static(static)
    train_p = static / "train.parquet"
    _write_synthetic_train_lib(train_p)

    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    _write_synthetic_c1_gate(bundle / "artifacts/c1_gate.json")

    cfg = PipelineConfig(
        stage1_kind="crossfit",
        use_c1_gate=True,
        use_analog=True,
        w_an=2.0,
        hidden_electron_shift="auto",
    )
    assets = InferenceAssets.load(bundle, static, cfg, device_name="cpu", strict=True)

    rows = [
        ("S1", 46.041865 + PROTON, "[M+H]+", "positive", [29.01, 31.02, 45.03], [0.3, 0.7, 1.0]),
        ("S2", 46.041865 + PROTON, "[M+H]+", "positive", [15.02, 29.01, 45.03], [0.5, 0.6, 1.0]),
        ("S3", 60.057515 + PROTON, "[M+H]+", "positive", [29.01, 31.02, 43.02, 59.05], [0.3, 0.7, 0.8, 1.0]),
        ("S4", 74.073165 + PROTON, "[M+H]+", "positive", [29.01, 31.02, 41.04, 57.07, 73.06], [0.2, 0.6, 0.5, 0.8, 1.0]),
        ("S5", 100.052430 + PROTON, "[M+H]+", "positive", [43.02, 58.04, 69.03, 85.03, 101.06], [0.3, 0.5, 0.8, 0.9, 1.0]),
        ("S6_NEG", 60.057515 - PROTON, "[M-H]-", "negative", [29.01, 43.02, 59.05], [0.4, 0.7, 1.0]),
    ]
    df_clean = pl.DataFrame(
        [
            {
                "molecule_id": mid,
                "precursor_mz": pmz,
                "adduct": add,
                "ionization_mode": mode,
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": its,
                "collision_energy_ev": 20.0,
                "instrument_type": "timsTOF",
            }
            for mid, pmz, add, mode, mzs, its in rows
        ]
    )
    df_pos_e = perturb.apply_pos_electron_shift(df_clean, 1.0, shift_ms2=True)

    captured_raw: list[list[list[dict]]] = []
    from casmi.models.isophys import score as iso_score_mod

    def _spy_iso(model, raw_bags, smis_list, device, *, tta_ppm_grid=(0.0,), tta_ce_grid=(0.0,), analog_index=None, **kw):
        captured_raw.append(raw_bags)
        return [{"score": np.zeros(len(sl), dtype=np.float32)} for sl in smis_list]

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso)
    assets_iso = InferenceAssets(
        device=assets.device,
        stage1_kind=assets.stage1_kind,
        cat=assets.cat,
        store_smi=assets.store_smi,
        ext_smi=assets.ext_smi,
        crossfit_model=assets.crossfit_model,
        crossfit_prior=assets.crossfit_prior,
        adduct_vocab=assets.adduct_vocab,
        isophys_model=SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
        c1_gate_model=assets.c1_gate_model,
        c1_lib=assets.c1_lib,
        analog_index=assets.analog_index,
    )
    cfg_iso = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        use_c1_gate=True,
        use_analog=True,
        w_iso=1.0,
        w_an=2.0,
        hidden_electron_shift="auto",
    )
    res_clean = predict_dataframe(df_clean, assets_iso, cfg_iso, strict=True, return_intermediates=True)
    res_shift = predict_dataframe(df_pos_e, assets_iso, cfg_iso, strict=True, return_intermediates=True)

    assert res_clean.report["resolved_electron_shift"] is False
    assert res_shift.report["resolved_electron_shift"] is True
    assert res_clean.ranked_smiles == res_shift.ranked_smiles
    assert res_clean.ranked_keys == res_shift.ranked_keys
    assert res_clean.intermediates is not None and res_shift.intermediates is not None
    for mid in ("S1", "S2", "S3", "S4", "S5", "S6_NEG"):
        assert res_clean.intermediates[mid]["cand_keys"] == res_shift.intermediates[mid]["cand_keys"]
        assert np.allclose(
            res_clean.intermediates[mid]["cand_scores"],
            res_shift.intermediates[mid]["cand_scores"],
            atol=1e-6,
        )
    assert len(captured_raw) == 2
    for bag_c, bag_s in zip(captured_raw[0], captured_raw[1], strict=True):
        for sc_c, sc_s in zip(bag_c, bag_s, strict=True):
            assert sc_c["precursor_mz"] == pytest.approx(sc_s["precursor_mz"], abs=1e-12)
            assert np.allclose(sc_c["mz"], sc_s["mz"], atol=1e-12)


def test_isotope_preservation_smart_scan_selection_and_fallbacks():
    from casmi.pipeline.crossfit.inference import _select_bag_scans
    from casmi.pipeline.crossfit.serve import FALLBACK_SMILES

    assert PipelineConfig().above_precursor_da == 2.5
    assert PipelineConfig.from_dict({"schema": PIPELINE_CONFIG_SCHEMA, "above_precursor_da": 2.0}).above_precursor_da == 2.0

    pmz = 300.1234
    frag_mzs = np.linspace(50.0, 290.0, 120)
    frag_its = np.linspace(0.5, 1.0, 120)
    iso_mzs = np.array([pmz, pmz + 1.00335, pmz + 2.00671])
    iso_its = np.array([0.05, 0.01, 0.002])
    cmz, _cit = clean_ms2_peaks(
        np.concatenate([frag_mzs, iso_mzs]),
        np.concatenate([frag_its, iso_its]),
        pmz,
        max_peaks=96,
    )
    assert len(cmz) == 96
    for target in iso_mzs:
        assert np.any(np.isclose(cmz, target, atol=1e-6))

    ring_mzs = np.linspace(pmz - 0.04, pmz + 2.4, 110)
    ring_its = np.linspace(0.001, 0.05, 110)
    cmz_ring, _ = clean_ms2_peaks(
        np.concatenate([frag_mzs, ring_mzs]),
        np.concatenate([frag_its, ring_its]),
        pmz,
        max_peaks=96,
    )
    assert len(cmz_ring) == 96
    assert int(np.count_nonzero(cmz_ring >= pmz - 0.05)) == 4
    assert int(np.count_nonzero(cmz_ring < pmz - 0.05)) == 92

    df_scans = pl.DataFrame(
        [
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": "20;40;60 eV", "ms2_mzs": [50.0, 60.0], "ms2_normalized_intensities": [0.5, 1.0], "base_peak_intensity": 100.0},
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": 20.0, "ms2_mzs": [50.0, 60.0, 70.0], "ms2_normalized_intensities": [0.4, 0.8, 1.0], "base_peak_intensity": 500.0},
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": 40.0, "ms2_mzs": [50.0, 60.0], "ms2_normalized_intensities": [0.4, 1.0], "base_peak_intensity": 400.0},
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": 60.0, "ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0], "base_peak_intensity": 300.0},
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": "20;80 eV", "ms2_mzs": [50.0, 80.0], "ms2_normalized_intensities": [0.5, 1.0], "base_peak_intensity": 200.0},
            {"molecule_id": "M", "adduct": "[M+Na]+", "ionization_mode": "positive", "collision_energy_ev": 20.0, "ms2_mzs": [50.0, 90.0], "ms2_normalized_intensities": [0.5, 1.0], "base_peak_intensity": 150.0},
            {"molecule_id": "M", "adduct": "[M-H]-", "ionization_mode": "negative", "collision_energy_ev": 20.0, "ms2_mzs": [45.0, 85.0], "ms2_normalized_intensities": [0.5, 1.0], "base_peak_intensity": 120.0},
        ]
    )
    all_idx = list(range(df_scans.height))
    assert _select_bag_scans(df_scans, all_idx, 7) == [1, 2, 3, 4, 5, 6]
    sel_6 = _select_bag_scans(df_scans, all_idx, 6)
    assert sel_6 == [1, 2, 3, 4, 5, 6]
    sel_3 = _select_bag_scans(df_scans, all_idx, 3)
    assert len(sel_3) == 3
    assert 6 in sel_3
    assert 5 in sel_3
    assert 1 in sel_3

    df_empty_ce = pl.DataFrame(
        [
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": "20;40 eV", "ms2_mzs": [50.0, 60.0], "ms2_normalized_intensities": [0.5, 1.0]},
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": 20.0, "ms2_mzs": [50.0], "ms2_normalized_intensities": [1.0]},
            {"molecule_id": "M", "adduct": "[M+H]+", "ionization_mode": "positive", "collision_energy_ev": 40.0, "ms2_mzs": [], "ms2_normalized_intensities": []},
        ]
    )
    assert 0 in _select_bag_scans(df_empty_ce, [0, 1, 2], 2)

    assert len(FALLBACK_SMILES) == 30
    fb_keys = []
    for smi in FALLBACK_SMILES:
        assert Chem.MolFromSmiles(smi) is not None
        mk = metric_key(smi)
        assert mk is not None
        fb_keys.append(mk)
    assert len(set(fb_keys)) == 30


def test_isophys_tta_analog_forwarding_c3_pms3_and_c1_extlib(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cfg_tta = PipelineConfig(
        use_c1_gate=True,
        use_c1_extlib=True,
        iso_tta_ppm=[-2.0, 0.0, 2.0],
        iso_tta_ce=[-5.0, 0.0, 5.0],
        c1_tol_ppm=10.0,
        c1_centroid_da=0.005,
    )
    assert cfg_tta.iso_tta_ppm == (-2.0, 0.0, 2.0)
    assert cfg_tta.iso_tta_ce == (-5.0, 0.0, 5.0)
    cfg_p = tmp_path / "cfg_tta.json"
    cfg_tta.save(cfg_p)
    assert PipelineConfig.load(cfg_p) == cfg_tta

    for bad_kw in (
        {"iso_tta_ppm": ()},
        {"iso_tta_ppm": (float("nan"),)},
        {"iso_tta_ce": (True,)},
        {"use_c1_gate": False, "use_c1_extlib": True},
        {"c1_tol_ppm": -1.0},
        {"c1_centroid_da": -0.01},
    ):
        with pytest.raises(ValueError):
            PipelineConfig(**bad_kw)

    static = tmp_path / "static"
    _build_synthetic_static(static)
    _write_synthetic_train_lib(static / "train.parquet")
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    _write_synthetic_c1_gate(bundle / "artifacts/c1_gate.json")

    cfg_c1_ext = PipelineConfig(stage1_kind="crossfit", use_c1_gate=True, use_c1_extlib=True, hidden_electron_shift="false")
    with pytest.raises(FileNotFoundError, match="C1 external library"):
        InferenceAssets.load(bundle, static, cfg_c1_ext, device_name="cpu", strict=True)

    ext_dir = static / "library_open_v2"
    ext_dir.mkdir()
    (ext_dir / "library.json").write_text(json.dumps({"format": 3}), encoding="utf-8")
    ext_smi = "CCC(C)O"
    ext_mk = metric_key(ext_smi)
    m_ext = c1_gate.formula_mass("C4H10O")
    pl.DataFrame({
        "mol_id": pl.Series([1], dtype=pl.UInt32),
        "key": [ext_mk],
        "smiles": [ext_smi],
        "formula": ["C4H10O"],
        "mass": [m_ext],
    }).write_parquet(ext_dir / "structures.parquet")
    pl.DataFrame({
        "spec_id": pl.Series([1], dtype=pl.UInt32),
        "mol_id": pl.Series([1], dtype=pl.UInt32),
        "high_res": [False],
        "adduct": ["[M+H]+"],
        "mode": ["positive"],
        "precursor_mz": [m_ext + PROTON],
        "mz": [[31.02, 45.03, 59.05]],
        "intensity": [[0.4, 0.8, 1.0]],
    }).write_parquet(ext_dir / "spectra.parquet")
    with pytest.raises(ValueError, match="0 valid spectra"):
        InferenceAssets.load(bundle, static, cfg_c1_ext, device_name="cpu", strict=True)

    pl.DataFrame({
        "spec_id": pl.Series([1], dtype=pl.UInt32),
        "mol_id": pl.Series([1], dtype=pl.UInt32),
        "high_res": [True],
        "adduct": ["[M+H]+"],
        "mode": ["positive"],
        "precursor_mz": [m_ext + PROTON],
        "mz": [[31.02, 45.03, 59.05]],
        "intensity": [[0.4, 0.8, 1.0]],
    }).write_parquet(ext_dir / "spectra.parquet")

    other_lib = static / "library"
    other_lib.mkdir()
    (other_lib / "library.json").write_text(json.dumps({"format": 1}), encoding="utf-8")
    pl.DataFrame({"mol_id": pl.Series([], dtype=pl.UInt32), "key": [], "smiles": []}).write_parquet(other_lib / "structures.parquet")
    pl.DataFrame({"mol_id": pl.Series([], dtype=pl.UInt32), "adduct": [], "precursor_mz": []}).write_parquet(other_lib / "spectra.parquet")

    assets_ext = InferenceAssets.load(bundle, static, cfg_c1_ext, device_name="cpu", strict=True)
    assert assets_ext.has_c1_extlib is True
    assert assets_ext.c1_lib is not None and assets_ext.c1_lib.n_ext == 1

    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q_EXT",
                "precursor_mz": m_ext + PROTON,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": [31.02, 45.03, 59.05],
                "ms2_normalized_intensities": [0.4, 0.8, 1.0],
            }
        ]
    )
    res_ext = predict_dataframe(df_q, assets_ext, cfg_c1_ext, strict=True, return_intermediates=True)
    assert res_ext.report["has_c1_extlib"] is True
    assert res_ext.intermediates is not None
    assert any(h["key"] == ext_mk for h in res_ext.intermediates["Q_EXT"]["c1_hits"])

    seen_iso_kw: dict[str, object] = {}
    from casmi.models.isophys import score as iso_score_mod

    def _spy_iso_v4(model, raw_bags, smis_list, device, *, tta_ppm_grid=(0.0,), tta_ce_grid=(0.0,), analog_index=None, **kw):
        seen_iso_kw["tta_ppm_grid"] = tta_ppm_grid
        seen_iso_kw["tta_ce_grid"] = tta_ce_grid
        seen_iso_kw["analog_index"] = analog_index
        return [{"score": np.zeros(len(sl), dtype=np.float32)} for sl in smis_list]

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_v4)
    class _IsoAnalogStub:
        def to_gpu_tables(self, device):
            return None

    fake_analog_engine = object()
    fake_iso_analog = _IsoAnalogStub()
    c3_cands = {
        "Q_EXT": [
            {"smiles": "c1ccc2ccccc2c1", "s1": 0.5, "cross": 0.0, "iso": 0.0, "an": 0.0, "pms3": 0.0},
            {"smiles": "c1ccc2cc3ccccc3cc2c1", "s1": 0.5, "cross": 0.0, "iso": 0.0, "an": 0.0, "pms3": 1.0},
        ]
    }
    assets_combo = InferenceAssets(
        device=assets_ext.device,
        stage1_kind=assets_ext.stage1_kind,
        cat=assets_ext.cat,
        store_smi=assets_ext.store_smi,
        ext_smi=assets_ext.ext_smi,
        crossfit_model=assets_ext.crossfit_model,
        crossfit_prior=assets_ext.crossfit_prior,
        adduct_vocab=assets_ext.adduct_vocab,
        isophys_model=SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=96)),
        analog_index=fake_analog_engine,
        c3_candidates=c3_cands,
    )
    cfg_combo = PipelineConfig(
        stage1_kind="crossfit",
        use_isophys=True,
        iso_tta_ppm=(-3.0, 0.0, 3.0),
        iso_tta_ce=(-10.0, 0.0, 10.0),
        use_c3=True,
        c3_splice_score=5.0,
        c3_max_inject=4,
        hidden_electron_shift="false",
    )
    res_combo = predict_dataframe(df_q, assets_combo, cfg_combo, strict=True)
    assert seen_iso_kw["tta_ppm_grid"] == (-3.0, 0.0, 3.0)
    assert seen_iso_kw["tta_ce_grid"] == (-10.0, 0.0, 10.0)
    assert seen_iso_kw["analog_index"] is None
    assert "c1ccc2cc3ccccc3cc2c1" in res_combo.ranked_smiles["Q_EXT"]
    assert "c1ccc2ccccc2c1" not in res_combo.ranked_smiles["Q_EXT"]

    assets_combo.isophys_analog_index = fake_iso_analog
    seen_iso_kw.clear()
    predict_dataframe(df_q, assets_combo, cfg_combo, strict=True)
    assert seen_iso_kw["analog_index"] is fake_iso_analog

    seen_iso_kw.clear()
    predict_dataframe(df_q, assets_combo, cfg_combo, mask=ReferenceMask(), strict=True)
    assert seen_iso_kw["analog_index"] is fake_iso_analog

    seen_iso_kw.clear()
    predict_dataframe(df_q, assets_combo, cfg_combo, mask=ReferenceMask(removed_keys={ext_mk}), strict=True)
    assert seen_iso_kw["analog_index"] is None

    def _spy_iso_empty(model, raw_bags, smis_list, device, **kw):
        return [{"score": np.zeros(len(sl), dtype=np.float32), "valid": np.zeros(len(sl), dtype=np.bool_)} for sl in smis_list]

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_iso_empty)
    res_empty_iso = predict_dataframe(df_q, assets_combo, cfg_combo, strict=True)
    assert res_empty_iso.report["iso_partial_deadline_queries"] == 1

    res_ext_masked = predict_dataframe(
        df_q, assets_ext, cfg_c1_ext, mask=ReferenceMask(removed_keys={ext_mk}), strict=True, return_intermediates=True
    )
    assert res_ext_masked.intermediates is not None
    assert not any(h["key"] == ext_mk for h in res_ext_masked.intermediates["Q_EXT"]["c1_hits"])


def test_isophys_pre_denoise_skips_pre_truncation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from casmi.models.isophys.analog import denoise_peaks_abc_iso_np
    from casmi.models.isophys.data import extract_bag_from_raw_scans
    from casmi.pipeline.crossfit.inference import _extract_raw_scans_clean, clean_ms2_peaks

    with pytest.raises(ValueError, match="max_peaks"):
        clean_ms2_peaks([100.0], [1.0], 200.0, max_peaks=0)

    pmz = 350.15
    noise_mzs = np.linspace(120.45, 219.45, 100, dtype=np.float64)
    noise_its = np.linspace(0.50, 1.00, 100, dtype=np.float32)
    real_mzs = np.array([100.05 + i * 1.0005 for i in range(128)], dtype=np.float64)
    real_its = np.linspace(0.05, 0.30, 128, dtype=np.float32)
    all_mzs = np.concatenate([noise_mzs, real_mzs])
    all_its = np.concatenate([noise_its, real_its])

    cmz_all, cit_all = clean_ms2_peaks(all_mzs, all_its, pmz, max_peaks=None, above_precursor_da=2.5)
    assert len(cmz_all) == 228

    df_noisy = pl.DataFrame(
        [
            {
                "molecule_id": "Q_NOISY",
                "precursor_mz": pmz,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "ms2_mzs": all_mzs.tolist(),
                "ms2_normalized_intensities": all_its.tolist(),
            }
        ]
    )
    raw_unclipped = _extract_raw_scans_clean(
        df_noisy, [[0]], [0], max_scans=8, max_peaks=None, above_precursor_da=2.5
    )[0]
    bag_served = extract_bag_from_raw_scans(
        raw_unclipped, ("[M+H]+",), max_peaks=128, pre_denoise_abc_iso=True
    )
    dn_mz, dn_it = denoise_peaks_abc_iso_np(cmz_all, cit_all, pmz, 1)
    assert len(dn_mz) == 128
    assert np.allclose(bag_served["mzs"][0], np.sort(dn_mz))
    assert len(bag_served["mzs"][0]) == 128

    raw_clipped = _extract_raw_scans_clean(
        df_noisy, [[0]], [0], max_scans=8, max_peaks=128, above_precursor_da=2.5
    )[0]
    bag_clipped = extract_bag_from_raw_scans(
        raw_clipped, ("[M+H]+",), max_peaks=128, pre_denoise_abc_iso=True
    )
    assert len(bag_clipped["mzs"][0]) == 28

    static = tmp_path / "static"
    _build_synthetic_static(static)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    cfg_load = PipelineConfig(stage1_kind="crossfit", use_isophys=False, max_peaks=128, hidden_electron_shift="false")
    cfg_load.save(bundle / "artifacts" / PIPELINE_CONFIG_NAME)
    assets_base = InferenceAssets.load(bundle, static, cfg_load, device_name="cpu", strict=True)
    cfg_base = PipelineConfig(stage1_kind="crossfit", use_isophys=True, max_peaks=128, hidden_electron_shift="false")

    iso_score_mod = importlib.import_module("casmi.models.isophys.score")
    seen_lens: list[int] = []

    def _spy_single(model, raw_bags, smis_list, device, **kw):
        seen_lens.append(len(raw_bags[0][0]["mz"]))
        return [{"score": np.zeros(len(sl), dtype=np.float32)} for sl in smis_list]

    def _spy_ens(models, raw_bags, smis_list, device, **kw):
        seen_lens.append(len(raw_bags[0][0]["mz"]))
        return [{"score": np.zeros(len(sl), dtype=np.float32)} for sl in smis_list]

    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates", _spy_single)
    monkeypatch.setattr(iso_score_mod, "score_raw_bags_candidates_ensemble", _spy_ens)

    df_q = pl.DataFrame(
        [
            {
                "molecule_id": "Q_ISO",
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

    m_off = SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=128, pre_denoise_abc_iso=False))
    m_on = SimpleNamespace(cfg=SimpleNamespace(eval_max_peaks=128, pre_denoise_abc_iso=True))

    assets_off = InferenceAssets(
        device=assets_base.device,
        stage1_kind=assets_base.stage1_kind,
        cat=assets_base.cat,
        store_smi=assets_base.store_smi,
        ext_smi=assets_base.ext_smi,
        crossfit_model=assets_base.crossfit_model,
        crossfit_prior=assets_base.crossfit_prior,
        adduct_vocab=assets_base.adduct_vocab,
        isophys_model=m_off,
        iso_models=(m_off,),
    )
    predict_dataframe(df_q, assets_off, cfg_base, strict=True)
    assert seen_lens[-1] == 128

    assets_on = InferenceAssets(
        device=assets_base.device,
        stage1_kind=assets_base.stage1_kind,
        cat=assets_base.cat,
        store_smi=assets_base.store_smi,
        ext_smi=assets_base.ext_smi,
        crossfit_model=assets_base.crossfit_model,
        crossfit_prior=assets_base.crossfit_prior,
        adduct_vocab=assets_base.adduct_vocab,
        isophys_model=m_on,
        iso_models=(m_on,),
    )
    predict_dataframe(df_q, assets_on, cfg_base, strict=True)
    assert seen_lens[-1] == 220

    assets_mix = InferenceAssets(
        device=assets_base.device,
        stage1_kind=assets_base.stage1_kind,
        cat=assets_base.cat,
        store_smi=assets_base.store_smi,
        ext_smi=assets_base.ext_smi,
        crossfit_model=assets_base.crossfit_model,
        crossfit_prior=assets_base.crossfit_prior,
        adduct_vocab=assets_base.adduct_vocab,
        isophys_model=m_off,
        iso_models=(m_off, m_on),
    )
    predict_dataframe(df_q, assets_mix, cfg_base, strict=True)
    assert seen_lens[-1] == 220

    from casmi.pipeline.crossfit.c3_pseudo_ms3 import _prep_subspec

    sub_mzs = np.concatenate([np.array([50.0, 80.0, 110.0]), np.linspace(40.1, 140.1, 3000)])
    sub_ins = np.concatenate([np.array([1.0, 0.8, 0.6]), np.full(3000, 1e-4)])
    prep = _prep_subspec(sub_mzs, sub_ins, cutoff=150.0)
    assert prep is not None
    assert len(prep[0]) == 128
    assert float(prep[1][np.argmin(np.abs(prep[0] - 50.0))]) > 0.55
