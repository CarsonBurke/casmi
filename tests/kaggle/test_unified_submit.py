from __future__ import annotations

import csv
import importlib.util
import json
import tarfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.pipeline.crossfit import catalogue, scorer
from casmi.pipeline.crossfit.serve import serve as crossfit_serve
from scripts.kaggle.stage_release import stage_release

ROOT = Path(__file__).resolve().parents[2]


def _load_submit():
    spec = importlib.util.spec_from_file_location("casmi_unified_submit", ROOT / "kaggle/submit.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_static(static_root: Path, *, split_fp: bool = False) -> None:
    store = static_root / "casmi-isomers-index"
    cat = static_root / "crossfit/catalogue"
    store.mkdir(parents=True)
    cat.mkdir(parents=True)

    smis = ["CCO", "CCCO", "CCCCO"]
    masses = np.array([46.041865, 60.057515, 74.073165], dtype=np.float64)
    fp_dir = (static_root / "casmi-isomers-morgan2") if split_fp else store
    fp_dir.mkdir(parents=True, exist_ok=True)
    np.save(fp_dir / "fp.npy", np.zeros((3, 32), dtype=np.uint64))
    np.save(store / "ident.npy", np.arange(3, dtype=np.uint64))
    np.save(store / "group_off.npy", np.array([0, 1, 2, 3], dtype=np.int64))
    np.save(store / "group_mass.npy", masses)
    np.save(store / "group_formula.npy", np.ones((3, 16), dtype=np.int16))
    raw = [s.encode("utf-8") for s in smis]
    offs = np.cumsum([0, *(len(x) for x in raw)], dtype=np.int64)
    np.save(store / "smiles_heap.npy", np.frombuffer(b"".join(raw), dtype=np.uint8))
    np.save(store / "smiles_off.npy", offs)
    (store / "meta.json").write_text(json.dumps({"build": "synthetic-1", "rows": 3}))

    np.save(cat / "prior.npy", np.zeros((3, len(catalogue.PRIOR)), dtype=np.float16))
    np.save(cat / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(cat / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(cat / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(cat / "ext_ok.npy", np.zeros((0,), dtype=bool))
    pl.DataFrame(
        {"metric_key": [], "ik14": [], "smiles": [], "formula": [], "charge": [], "primary_source": []},
        schema={"metric_key": pl.String, "ik14": pl.String, "smiles": pl.String, "formula": pl.String, "charge": pl.Int64, "primary_source": pl.String},
    ).write_parquet(cat / "ext.parquet")
    (cat / "manifest.json").write_text(
        json.dumps({"store_build": "synthetic-1", "store_rows": 3, "extension_rows": 0, "prior": list(catalogue.PRIOR)})
    )


def _write_test_and_sample(base: Path) -> tuple[Path, Path]:
    proton = 1.007276466621
    rows = [
        {"molecule_id": "M1", "precursor_mz": 46.041865 + proton, "adduct": "[M+H]+", "ms2_mzs": [31.02, 45.03], "ms2_normalized_intensities": [0.4, 1.0], "collision_energy_ev": 20.0, "instrument_type": "timsTOF"},
        {"molecule_id": "M2", "precursor_mz": 60.057515 + proton, "adduct": "[M+H]+", "ms2_mzs": [43.02, 59.05], "ms2_normalized_intensities": [0.8, 1.0], "collision_energy_ev": 20.0, "instrument_type": "timsTOF"},
        {"molecule_id": "M3", "precursor_mz": 74.073165 + proton, "adduct": "[M+H]+", "ms2_mzs": [57.07, 73.06], "ms2_normalized_intensities": [0.5, 1.0], "collision_energy_ev": 30.0, "instrument_type": "Orbitrap"},
    ]
    test_p = base / "test.parquet"
    pl.DataFrame(rows).write_parquet(test_p)
    sample_p = base / "sample_submission.csv"
    with sample_p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule_id", "smiles"])
        for mid in ("M3", "M1", "M2"):
            w.writerow([mid, "CCO"])
    return test_p, sample_p


def _write_tiny_scorer(path: Path, *, include_vocab: bool = True) -> None:
    cfg = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    model = scorer.Scorer(cfg)
    prior = scorer.Prior(len(catalogue.PRIOR))
    payload = {"config": model.describe(), "model": model.state_dict(), "prior": prior.state_dict()}
    if include_vocab:
        payload["adduct_vocab"] = {"[M+H]+": 6, "[M-H]-": 19}
    torch.save(payload, path)


def test_crossfit_serve_split_fp_chunking_and_vocab_guard(tmp_path):
    static = tmp_path / "static"
    _build_synthetic_static(static, split_fp=True)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt", include_vocab=False)
    test_p, _ = _write_test_and_sample(tmp_path)

    with pytest.raises(ValueError, match="adduct_vocab"):
        crossfit_serve(bundle, static, test_p, tmp_path / "p.csv", tmp_path / "r.json", strict=True, device_name="cpu")

    _write_tiny_scorer(bundle / "artifacts/scorer.pt", include_vocab=True)
    out_csv = tmp_path / "pred.csv"
    rep_json = tmp_path / "report.json"
    rep = crossfit_serve(bundle, static, test_p, out_csv, rep_json, strict=True, device_name="cpu", chunk_size=1)
    assert rep["n_queries"] == 3 and rep["n_fallbacks"] == 0
    lines = out_csv.read_text().splitlines()
    assert lines[0] == "molecule_id,smiles" and len(lines) == 4
    assert lines[1].startswith("M1,CCO;")


def test_stage_release_clean_archive_and_tamper_detection(tmp_path):
    submit = _load_submit()
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)
    bundle = tmp_path / "release"
    manifest = stage_release(
        out_dir=bundle,
        name="test-crossfit",
        entrypoint="casmi.pipeline.crossfit.serve",
        artifacts={"scorer.pt": ckpt},
        live_tree=True,
    )
    assert manifest["schema"] == "casmi.release.v1"
    with tarfile.open(bundle / "src.tar.gz", "r:gz") as tf:
        names = tf.getnames()
    assert len(names) == len(set(names))
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert submit.verify_bundle(bundle)["name"] == "test-crossfit"

    (bundle / "artifacts/scorer.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity mismatch"):
        submit.verify_bundle(bundle)


def test_unified_submit_nested_bundle_smoke_and_sharded_rerun(tmp_path):
    submit = _load_submit()
    input_root = tmp_path / "input"
    _build_synthetic_static(input_root, split_fp=True)
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)

    bundle = input_root / "datasets/owner/my-release"
    stage_release(
        out_dir=bundle,
        name="test-crossfit",
        entrypoint="casmi.pipeline.crossfit.serve",
        artifacts={"scorer.pt": ckpt},
        serve_args=["--device", "cpu"],
        commit_smoke_n=2,
        live_tree=True,
    )
    test_p, sample_p = _write_test_and_sample(tmp_path)

    out_smoke = tmp_path / "smoke_sub.csv"
    rep_smoke = submit.run(
        input_root=input_root,
        bundle=None,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=out_smoke,
        work_dir=tmp_path / "work_smoke",
        full_rerun=False,
        gpus=0,
    )
    assert rep_smoke["mode"] == "commit_smoke" and rep_smoke["smoke_queries"] == 2
    smoke_ids = [r[0] for r in list(csv.reader(out_smoke.open()))[1:]]
    assert smoke_ids == ["M3", "M1", "M2"]

    out_full = tmp_path / "full_sub.csv"
    rep_full = submit.run(
        input_root=input_root,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=out_full,
        work_dir=tmp_path / "work_full",
        full_rerun=True,
        gpus=2,
    )
    assert rep_full["mode"] == "full_rerun" and rep_full["total_queries"] == 3 and rep_full["total_fallbacks"] == 0
    full_rows = list(csv.reader(out_full.open()))[1:]
    assert [r[0] for r in full_rows] == ["M3", "M1", "M2"]
    assert full_rows[0][1].startswith("CCCCO;")
    assert full_rows[1][1].startswith("CCO;")
    assert full_rows[2][1].startswith("CCCO;")


def test_unified_submit_fails_closed_on_high_fallback_rate_and_respects_cuda_env(tmp_path, monkeypatch):
    submit = _load_submit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert submit._visible_gpus(None) == ["2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert submit._visible_gpus(None) == []

    input_root = tmp_path / "input"
    _build_synthetic_static(input_root)
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)

    bundle = input_root / "my-release"
    stage_release(
        out_dir=bundle,
        name="test-fallback-guard",
        entrypoint="casmi.pipeline.crossfit.serve",
        artifacts={"scorer.pt": ckpt},
        serve_args=["--device", "cpu"],
        max_fallback_rate=0.05,
        live_tree=True,
    )
    test_p = tmp_path / "miss.parquet"
    pl.DataFrame(
        [{"molecule_id": "M1", "precursor_mz": 999.999, "adduct": "[M+H]+", "ms2_mzs": [100.0], "ms2_normalized_intensities": [1.0]}]
    ).write_parquet(test_p)
    sample_p = tmp_path / "sample.csv"
    sample_p.write_text("molecule_id,smiles\nM1,CCO\n")

    with pytest.raises(RuntimeError, match="fallback rate"):
        submit.run(
            input_root=input_root,
            bundle=bundle,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=tmp_path / "out.csv",
            work_dir=tmp_path / "work",
            full_rerun=True,
            gpus=0,
        )


def test_stage_release_rejects_bad_entrypoint(tmp_path):
    ckpt = tmp_path / "scorer.pt"
    ckpt.write_bytes(b"x")
    with pytest.raises(ValueError, match="entrypoint"):
        stage_release(
            out_dir=tmp_path / "bundle",
            name="bad",
            entrypoint="casmi.pipeline.crossfit.serve:main",
            artifacts={"scorer.pt": ckpt},
            live_tree=True,
        )


def test_serve_follows_symlinks_and_checks_prior_names(tmp_path):
    from casmi.pipeline.crossfit import serve as cf_serve

    real_static = tmp_path / "real_static"
    _build_synthetic_static(real_static)
    linked = tmp_path / "linked_static"
    linked.mkdir()
    (linked / "isomers").symlink_to(real_static / "casmi-isomers-index")
    (linked / "catalogue").symlink_to(real_static / "crossfit/catalogue")
    (linked / "loop").symlink_to(linked)

    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    ckpt = bundle / "artifacts/scorer.pt"
    _write_tiny_scorer(ckpt)
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    data["prior_names"] = ["wrong_a", "wrong_b", "wrong_c"]
    torch.save(data, ckpt)
    test_p = tmp_path / "t.parquet"
    pl.DataFrame(
        [{"molecule_id": "M1", "precursor_mz": 47.04914, "adduct": "[M+H]+", "ms2_mzs": [31.0], "ms2_normalized_intensities": [1.0]}]
    ).write_parquet(test_p)

    with pytest.raises(ValueError, match="prior_names"):
        cf_serve.serve(bundle, linked, test_p, tmp_path / "o.csv", tmp_path / "r.json", device_name="cpu")
