from __future__ import annotations

import csv
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.core import device as casmi_device
from casmi.core import runtime as casmi_runtime
from casmi.pipeline.crossfit import catalogue, scorer
from casmi.pipeline.crossfit.serve import serve as crossfit_serve
from scripts.kaggle.rehearse_release import rehearse
from scripts.kaggle.stage_release import (
    DEFAULT_COMMIT_TIMEOUT_S,
    DEFAULT_SHARD_TIMEOUT_S,
    DEFAULT_SOFT_DEADLINE_S,
    stage_release,
)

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
    with out_smoke.open("r", encoding="utf-8", newline="") as f:
        smoke_ids = [r[0] for r in list(csv.reader(f))[1:]]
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
    with out_full.open("r", encoding="utf-8", newline="") as f:
        full_rows = list(csv.reader(f))[1:]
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


def test_stage_release_defaults_dirty_guard_and_validation(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src/casmi").mkdir(parents=True)
    (repo / "src/casmi/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/demo.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    art = tmp_path / "a.bin"
    art.write_bytes(b"ok")

    manifest = stage_release(
        out_dir=tmp_path / "rel_clean",
        name="clean",
        entrypoint="casmi.demo",
        artifacts={"a.bin": art},
        repo=repo,
        live_tree=False,
    )
    assert manifest["live_tree"] is False
    assert manifest["serve"]["shard_timeout_s"] == DEFAULT_SHARD_TIMEOUT_S
    assert manifest["serve"]["soft_deadline_s"] == DEFAULT_SOFT_DEADLINE_S
    assert manifest["serve"]["commit_timeout_s"] == DEFAULT_COMMIT_TIMEOUT_S

    (repo / "src/casmi/demo.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        stage_release(
            out_dir=tmp_path / "rel_dirty",
            name="dirty",
            entrypoint="casmi.demo",
            artifacts={"a.bin": art},
            repo=repo,
            live_tree=False,
        )

    live_manifest = stage_release(
        out_dir=tmp_path / "rel_live",
        name="live",
        entrypoint="casmi.demo",
        artifacts={"a.bin": art},
        repo=repo,
        live_tree=True,
    )
    assert live_manifest["live_tree"] is True

    with pytest.raises(ValueError, match="soft_deadline_s"):
        stage_release(
            out_dir=tmp_path / "rel_bad_to",
            name="bad-to",
            entrypoint="casmi.demo",
            artifacts={"a.bin": art},
            shard_timeout_s=100.0,
            soft_deadline_s=100.0,
            repo=repo,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="artifact relative path"):
        stage_release(
            out_dir=tmp_path / "rel_bad_art",
            name="bad-art",
            entrypoint="casmi.demo",
            artifacts={"../escape.bin": art},
            repo=repo,
            live_tree=True,
        )


def test_submit_validation_timeouts_and_mass_sharding(tmp_path):
    submit = _load_submit()

    st, sd, ct = submit._resolve_timeouts({})
    assert st == submit.DEFAULT_SHARD_TIMEOUT_S
    assert sd == submit.DEFAULT_SOFT_DEADLINE_S
    assert ct == submit.DEFAULT_COMMIT_TIMEOUT_S

    st2, sd2, _ = submit._resolve_timeouts({"shard_timeout_s": 0})
    assert st2 is None and sd2 == submit.DEFAULT_SOFT_DEADLINE_S

    st3, sd3, _ = submit._resolve_timeouts({"shard_timeout_s": 600.0})
    assert st3 == 600.0 and sd3 == pytest.approx(510.0)

    bad_sample = tmp_path / "dup_sample.csv"
    bad_sample.write_text("molecule_id,smiles\nM1,CCO\nM1,CCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        submit._read_sample_ids(bad_sample)

    for bad_smi in ("", " ", "CCO; ;CCC", "CCO;NaN", "CCO;CCO", "CCO,CCC", "CCO;CC O"):
        with pytest.raises(ValueError):
            submit._validate_smiles_field("M1", bad_smi)
    assert submit._validate_smiles_field("M1", "CCO;CCCO") == "CCO;CCCO"

    bad_pred = tmp_path / "dup_pred.csv"
    bad_pred.write_text("molecule_id,smiles\nM1,CCO\nM1,CCCO\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        submit._read_pred_csv(bad_pred)

    df = pl.DataFrame(
        [
            {"molecule_id": f"M{i:02d}", "precursor_mz": 100.0 + i * 10.0}
            for i in range(16)
        ]
    )
    sample_ids = [f"M{i:02d}" for i in range(16)] + ["MISSING_1"]
    groups, missing = submit._build_shard_groups(df, sample_ids, 2)
    assert missing == ["MISSING_1"]
    assert len(groups) == 2
    assert len(groups[0]) == 8 and len(groups[1]) == 8
    assert set(groups[0]).isdisjoint(set(groups[1]))
    assert set(groups[0]) | set(groups[1]) == {f"M{i:02d}" for i in range(16)}


def test_prepare_torch_site_filters_non_site_and_checks_size(tmp_path):
    submit = _load_submit()
    inp = tmp_path / "input"
    wheels_only = inp / "casmi-torch"
    wheels_only.mkdir(parents=True)
    (wheels_only / "casmi-torch.json").write_text(json.dumps({"wheels": ["torch.whl"]}), encoding="utf-8")
    assert submit.prepare_torch_site(inp, tmp_path / "w0") is None

    site_dir = inp / "casmi-torch-site"
    site_dir.mkdir(parents=True)
    payload_src = tmp_path / "payload"
    payload_src.mkdir()
    (payload_src / "marker.txt").write_text("ok", encoding="utf-8")
    archive = site_dir / "torch-site.bin"
    with tarfile.open(archive, "w") as tf:
        tf.add(payload_src / "marker.txt", arcname="marker.txt")
    (site_dir / "casmi-torch.json").write_text(json.dumps({"site": "torch-site.bin"}), encoding="utf-8")
    (site_dir / "casmi-release.json").write_text(
        json.dumps({"files": {"torch-site.bin": {"bytes": archive.stat().st_size}}}),
        encoding="utf-8",
    )

    out = submit.prepare_torch_site(inp, tmp_path / "w1")
    assert out is not None and (out / "marker.txt").read_text(encoding="utf-8") == "ok"

    (site_dir / "casmi-release.json").write_text(
        json.dumps({"files": {"torch-site.bin": {"bytes": archive.stat().st_size + 1}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="size mismatch"):
        submit.prepare_torch_site(inp, tmp_path / "w2")


def test_runtime_helpers_force_fp16_and_soft_deadline_degradation(tmp_path, monkeypatch):
    monkeypatch.setenv("CASMI_FORCE_FP16", "1")
    assert casmi_device.force_fp16() is True
    assert casmi_device.amp_dtype("cuda") is torch.float16
    monkeypatch.delenv("CASMI_FORCE_FP16")

    monkeypatch.setenv("CASMI_SHARD_WORKERS", "3")
    assert casmi_runtime.shard_workers(default=1) == 3
    monkeypatch.setenv("CASMI_DEADLINE_EPOCH", str(time.time() - 5.0))
    assert casmi_runtime.deadline_exceeded() is True
    rss = casmi_runtime.rss_stats_mb()
    assert rss["self_mb"] > 0.0

    static = tmp_path / "static"
    _build_synthetic_static(static)
    bundle = tmp_path / "bundle"
    (bundle / "artifacts").mkdir(parents=True)
    _write_tiny_scorer(bundle / "artifacts/scorer.pt")
    test_p, _ = _write_test_and_sample(tmp_path)
    out_csv = tmp_path / "pred.csv"
    rep_json = tmp_path / "rep.json"

    rep = crossfit_serve(bundle, static, test_p, out_csv, rep_json, strict=False, device_name="cpu")
    assert rep["n_queries"] == 3
    assert rep["deadline_degraded_queries"] == 3
    assert rep["n_fallbacks"] == 0
    assert "elapsed_s" in rep and "rss_mb" in rep


def test_commit_smoke_pass_line_and_rehearse_gate(tmp_path):
    input_root = tmp_path / "input"
    _build_synthetic_static(input_root, split_fp=True)
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)
    bundle = input_root / "my-release"
    stage_release(
        out_dir=bundle,
        name="test-rehearse",
        entrypoint="casmi.pipeline.crossfit.serve",
        artifacts={"scorer.pt": ckpt},
        serve_args=["--device", "cpu"],
        commit_smoke_n=2,
        live_tree=True,
    )
    test_p, sample_p = _write_test_and_sample(tmp_path)

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "kaggle/submit.py"),
            "--input-root",
            str(input_root),
            "--bundle",
            str(bundle),
            "--test",
            str(test_p),
            "--sample",
            str(sample_p),
            "--out",
            str(tmp_path / "smoke.csv"),
            "--work",
            str(tmp_path / "work_cli"),
            "--gpus",
            "0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert re.search(r"commit-stub preflight PASS in [0-9][0-9.]*s", proc.stdout)

    summary = rehearse(
        input_root=input_root,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        shards=2,
        gpus=0,
        cpus=2,
        target_queries=100,
        max_projected_hours=10.0,
        max_rss_gb=64.0,
    )
    assert summary["passed"] is True and summary["shards"] == 2 and summary["scored_queries"] == 3

    with pytest.raises(RuntimeError, match="rehearsal gate FAILED"):
        rehearse(
            input_root=input_root,
            bundle=bundle,
            test_path=test_p,
            sample_csv=sample_p,
            shards=2,
            gpus=0,
            cpus=2,
            target_queries=10000,
            max_projected_hours=1e-6,
            max_rss_gb=64.0,
        )


def test_shard_tracker_timeout_and_failure_context(tmp_path):
    submit = _load_submit()
    tracker = submit._ShardTracker()
    log_p = tmp_path / "fail.log"
    with pytest.raises(RuntimeError, match=r"shard-fail exited with code 2.*boom-marker"):
        tracker.run(
            [sys.executable, "-c", "import sys; print('boom-marker', flush=True); sys.exit(2)"],
            dict(submit.os.environ),
            10.0,
            log_path=log_p,
            label="shard-fail",
        )
    assert "boom-marker" in log_p.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"shard-to timed out.*before-sleep"):
        tracker.run(
            [sys.executable, "-c", "import time; print('before-sleep', flush=True); time.sleep(10)"],
            dict(submit.os.environ),
            0.3,
            log_path=tmp_path / "to.log",
            label="shard-to",
        )


def test_submit_missing_in_test_and_stage_cli_flags(tmp_path):
    submit = _load_submit()
    input_root = tmp_path / "input"
    _build_synthetic_static(input_root, split_fp=True)
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)
    bundle = input_root / "cli-release"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/kaggle/stage_release.py"),
            "--out",
            str(bundle),
            "--name",
            "cli-test",
            "--entrypoint",
            "casmi.pipeline.crossfit.serve",
            "--artifact",
            f"scorer.pt={ckpt}",
            "--serve-arg=--device",
            "--serve-arg=cpu",
            "--max-fallback-rate",
            "0.4",
            "--shard-timeout-s",
            "14400",
            "--soft-deadline-s",
            "12000",
            "--commit-timeout-s",
            "1000",
            "--live-tree",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    assert meta["shard_timeout_s"] == 14400.0 and meta["soft_deadline_s"] == 12000.0

    test_p, sample_p = _write_test_and_sample(tmp_path)
    with sample_p.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(["M_ABSENT", "CCO"])

    out_full = tmp_path / "missing_ok.csv"
    rep = submit.run(
        input_root=input_root,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=out_full,
        work_dir=tmp_path / "work_miss",
        full_rerun=True,
        gpus=0,
        shards=2,
    )
    assert rep["total_queries"] == 4
    assert rep["scored_queries"] == 3
    assert rep["missing_in_test"] == 1
    assert rep["total_fallbacks"] == 1
    assert rep["fallback_rate"] == pytest.approx(0.25)

    with sample_p.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        for i in range(4):
            w.writerow([f"M_ABSENT_{i}", "CCO"])
    with pytest.raises(RuntimeError, match="missing_in_test fallback rate"):
        submit.run(
            input_root=input_root,
            bundle=bundle,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=tmp_path / "missing_fail.csv",
            work_dir=tmp_path / "work_miss_fail",
            full_rerun=True,
            gpus=0,
        )


def test_soft_deadline_partial_degradation_cuda_env_and_os_rss(tmp_path, monkeypatch):
    submit = _load_submit()
    mod_dir = tmp_path / "fake_pkg"
    mod_dir.mkdir()
    (mod_dir / "fake_serve.py").write_text(
        "\n".join(
            [
                "import argparse, csv, json, os",
                "from pathlib import Path",
                "import polars as pl",
                "ap = argparse.ArgumentParser()",
                "ap.add_argument('--bundle', type=Path, required=True)",
                "ap.add_argument('--static-root', type=Path, required=True)",
                "ap.add_argument('--test', type=Path, required=True)",
                "ap.add_argument('--out', type=Path, required=True)",
                "ap.add_argument('--report', type=Path, required=True)",
                "ap.add_argument('--strict', action='store_true')",
                "ap.add_argument('--degrade-count', type=int, default=0)",
                "a = ap.parse_args()",
                "mids = list(dict.fromkeys(str(x) for x in pl.read_parquet(a.test)['molecule_id'].to_list()))",
                "deg = min(a.degrade_count, len(mids))",
                "with a.out.open('w', encoding='utf-8', newline='') as f:",
                "    w = csv.writer(f, lineterminator='\\n')",
                "    w.writerow(['molecule_id', 'smiles'])",
                "    for m in mids:",
                "        w.writerow([m, 'CCO'])",
                "rep = {",
                "    'n_queries': len(mids),",
                "    'n_fallbacks': 0,",
                "    'deadline_degraded_queries': deg,",
                "    'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES'),",
                "    'has_deadline': 'CASMI_DEADLINE_EPOCH' in os.environ,",
                "}",
                "a.report.write_text(json.dumps(rep), encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", f"{mod_dir}:{ROOT / 'src'}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")

    assert submit._visible_gpus(1) == ["2"]
    assert submit._visible_gpus(2) == ["2", "3"]
    assert submit._visible_gpus(0) == []

    inp = tmp_path / "input"
    inp.mkdir()
    test_p, sample_p = _write_test_and_sample(tmp_path)

    bundle_partial = inp / "rel_partial"
    stage_release(
        out_dir=bundle_partial,
        name="partial-deg",
        entrypoint="fake_serve",
        artifacts={},
        serve_args=["--degrade-count", "1"],
        max_fallback_rate=0.05,
        soft_deadline_s=3600.0,
        live_tree=True,
    )
    out_partial = tmp_path / "partial.csv"
    rep_partial = submit.run(
        input_root=inp,
        bundle=bundle_partial,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=out_partial,
        work_dir=tmp_path / "work_partial",
        full_rerun=True,
        gpus=0,
        shards=1,
    )
    assert rep_partial["degraded_queries"] == 1
    assert rep_partial["total_fallbacks"] == 0
    assert rep_partial["peak_shard_rss_mb"] > 0.0
    assert out_partial.is_file()
    raw_shard_rep = json.loads((tmp_path / "work_partial/shard_0.json").read_text(encoding="utf-8"))
    assert raw_shard_rep["cuda_visible"] == ""
    assert raw_shard_rep["has_deadline"] is True

    work_smoke = tmp_path / "work_smoke"
    work_smoke.mkdir(parents=True)
    (work_smoke / "smoke_pred.csv").write_text("stale", encoding="utf-8")
    (work_smoke / "smoke_report.json").write_text("stale", encoding="utf-8")
    rep_smoke = submit.run(
        input_root=inp,
        bundle=bundle_partial,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "smoke_out.csv",
        work_dir=work_smoke,
        full_rerun=False,
        gpus=0,
    )
    assert rep_smoke["report"]["cuda_visible"] == ""
    assert rep_smoke["smoke_peak_rss_mb"] > 0.0

    rep_1gpu = submit.run(
        input_root=inp,
        bundle=bundle_partial,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "one_gpu.csv",
        work_dir=tmp_path / "work_1gpu",
        full_rerun=True,
        gpus=1,
        shards=1,
    )
    assert rep_1gpu["visible_gpus"] == 1
    assert json.loads((tmp_path / "work_1gpu/shard_0.json").read_text(encoding="utf-8"))["cuda_visible"] == "2"

    bundle_all_deg = inp / "rel_all_deg"
    stage_release(
        out_dir=bundle_all_deg,
        name="all-deg",
        entrypoint="fake_serve",
        artifacts={},
        serve_args=["--degrade-count", "99"],
        max_fallback_rate=0.05,
        live_tree=True,
    )
    with pytest.raises(RuntimeError, match="deadline-degraded"):
        submit.run(
            input_root=inp,
            bundle=bundle_all_deg,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=tmp_path / "all_deg.csv",
            work_dir=tmp_path / "work_all_deg",
            full_rerun=True,
            gpus=0,
            shards=1,
        )


def test_stage_soft_deadline_zero_entrypoint_and_dot_artifact(tmp_path):
    submit = _load_submit()
    repo = tmp_path / "repo"
    (repo / "src/casmi/pkg_no_main").mkdir(parents=True)
    (repo / "src/casmi/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pkg_no_main/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pkg_with_main").mkdir(parents=True)
    (repo / "src/casmi/pkg_with_main/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pkg_with_main/__main__.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

    art = tmp_path / "a.bin"
    art.write_bytes(b"ok")

    with pytest.raises(FileNotFoundError, match="__main__.py"):
        stage_release(
            out_dir=tmp_path / "rel_no_main",
            name="no-main",
            entrypoint="casmi.pkg_no_main",
            artifacts={"a.bin": art},
            repo=repo,
        )

    with pytest.raises(ValueError, match="artifact relative path"):
        stage_release(
            out_dir=tmp_path / "rel_dot",
            name="dot-art",
            entrypoint="casmi.pkg_with_main",
            artifacts={".": art},
            repo=repo,
        )

    bundle_zero = tmp_path / "rel_zero"
    manifest = stage_release(
        out_dir=bundle_zero,
        name="zero-soft",
        entrypoint="casmi.pkg_with_main",
        artifacts={"a.bin": art},
        soft_deadline_s=0.0,
        repo=repo,
    )
    assert "soft_deadline_s" in manifest["serve"]
    assert manifest["serve"]["soft_deadline_s"] is None
    _, resolved_soft, _ = submit._resolve_timeouts(manifest["serve"])
    assert resolved_soft is None

    cli_out = tmp_path / "rel_cli_zero"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/kaggle/stage_release.py"),
            "--out",
            str(cli_out),
            "--name",
            "cli-zero",
            "--entrypoint",
            "casmi.pipeline.crossfit.serve",
            "--soft-deadline-s",
            "0",
            "--live-tree",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["soft_deadline_s"] is None
    cli_manifest = json.loads((cli_out / "casmi-release.json").read_text(encoding="utf-8"))
    assert "soft_deadline_s" in cli_manifest["serve"] and cli_manifest["serve"]["soft_deadline_s"] is None
    assert submit._resolve_timeouts(cli_manifest["serve"])[1] is None


def test_submit_bad_fallback_smiles_tracker_rlock_and_rehearse_edge_cases(tmp_path, monkeypatch):
    submit = _load_submit()
    tracker = submit._ShardTracker()
    with tracker._lock:
        tracker.cancel_all()

    tracker2 = submit._ShardTracker()
    elapsed, rss_mb = tracker2.run(
        [sys.executable, "-c", "print('ok', flush=True)"],
        dict(submit.os.environ),
        10.0,
        log_path=tmp_path / "ok.log",
        label="ok-shard",
    )
    assert elapsed >= 0.0 and rss_mb > 0.0

    inp = tmp_path / "input"
    _build_synthetic_static(inp, split_fp=True)
    ckpt = tmp_path / "scorer.pt"
    _write_tiny_scorer(ckpt)
    bundle = inp / "bad_fb_release"
    stage_release(
        out_dir=bundle,
        name="bad-fb",
        entrypoint="casmi.pipeline.crossfit.serve",
        artifacts={"scorer.pt": ckpt},
        serve_args=["--device", "cpu"],
        live_tree=True,
    )
    mpath = bundle / "casmi-release.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["serve"]["fallback_smiles"] = "NaN"
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    test_p, sample_p = _write_test_and_sample(tmp_path)
    with pytest.raises(ValueError, match="sentinel SMILES"):
        submit.run(
            input_root=inp,
            bundle=bundle,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=tmp_path / "out.csv",
            work_dir=tmp_path / "w",
            full_rerun=True,
            gpus=0,
        )

    from scripts.kaggle import rehearse_release

    blank_sample = tmp_path / "blank_sample.csv"
    blank_sample.write_text("molecule_id,smiles\n\nM3,CCO\n\nM1,CCO\n", encoding="utf-8")
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    sub_test, sub_sample = rehearse_release._subset_inputs(test_p, blank_sample, 2, sub_dir)
    assert submit._read_sample_ids(sub_sample) == ["M3", "M1"]
    assert pl.read_parquet(sub_test).height == 2

    mdata["serve"]["fallback_smiles"] = "CCO"
    mpath.write_text(json.dumps(mdata), encoding="utf-8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    summary = rehearse(
        input_root=inp,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        shards=2,
        gpus=1,
        cpus=2,
        t4_gpu_factor=3.0,
        target_queries=100,
        max_projected_hours=10.0,
        max_rss_gb=64.0,
    )
    assert summary["visible_gpus"] == 1
    assert summary["gpu_contention_factor"] == 2.0
    assert summary["effective_t4_factor"] == 1.5

    class _FakeSubmit:
        _read_sample_ids = staticmethod(submit._read_sample_ids)
        _read_pred_csv = staticmethod(submit._read_pred_csv)
        _visible_gpus = staticmethod(submit._visible_gpus)

        @staticmethod
        def run(**kw):
            rep = submit.run(**kw)
            rep["peak_shard_rss_mb"] = 0.0
            return rep

    monkeypatch.setattr(rehearse_release, "_load_submit", lambda: _FakeSubmit)
    with pytest.raises(RuntimeError, match="peak_shard_rss_mb was not measured"):
        rehearse(
            input_root=inp,
            bundle=bundle,
            test_path=test_p,
            sample_csv=sample_p,
            shards=1,
            gpus=0,
            cpus=2,
            target_queries=100,
            max_projected_hours=10.0,
            max_rss_gb=64.0,
        )


def test_stage_release_pipeline_config_defaults_and_fail_closed(tmp_path):
    from casmi.pipeline.crossfit.pipeline_cfg import PIPELINE_CONFIG_NAME, PipelineConfig

    scorer_f = tmp_path / "scorer.pt"
    bag_f = tmp_path / "bag_model.pt"
    iso_f = tmp_path / "isophys.pt"
    c1_f = tmp_path / "c1_gate.json"
    c3_f = tmp_path / "c3_candidates.json"
    for f in (scorer_f, bag_f, iso_f, c1_f, c3_f):
        f.write_bytes(b"ok")

    cfg_cf = PipelineConfig(stage1_kind="crossfit", use_isophys=True, use_c1_gate=True, use_c3=True)
    cfg_cf_p = tmp_path / "cfg_cf.json"
    cfg_cf.save(cfg_cf_p)

    bundle_ok = tmp_path / "rel_cf_ok"
    manifest = stage_release(
        out_dir=bundle_ok,
        name="unified-cf",
        artifacts={"scorer.pt": scorer_f, "isophys.pt": iso_f, "c1_gate.json": c1_f, "c3_candidates.json": c3_f},
        pipeline_config=cfg_cf_p,
        repo=ROOT,
        live_tree=True,
    )
    assert manifest["serve"]["entrypoint"] == "casmi.pipeline.crossfit.serve_unified"
    assert f"artifacts/{PIPELINE_CONFIG_NAME}" in manifest["files"]
    assert PipelineConfig.load(bundle_ok / "artifacts" / PIPELINE_CONFIG_NAME) == cfg_cf

    with pytest.raises(ValueError, match="duplicate pipeline_config.json"):
        stage_release(
            out_dir=tmp_path / "rel_dup",
            name="dup",
            artifacts={
                "scorer.pt": scorer_f,
                "isophys.pt": iso_f,
                "c1_gate.json": c1_f,
                "c3_candidates.json": c3_f,
                PIPELINE_CONFIG_NAME: cfg_cf_p,
            },
            pipeline_config=cfg_cf_p,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="missing required artifacts.*scorer.pt"):
        stage_release(
            out_dir=tmp_path / "rel_miss_s1",
            name="miss-s1",
            artifacts={"isophys.pt": iso_f, "c1_gate.json": c1_f, "c3_candidates.json": c3_f},
            pipeline_config=cfg_cf_p,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="missing required artifacts.*isophys.pt"):
        stage_release(
            out_dir=tmp_path / "rel_miss_iso",
            name="miss-iso",
            artifacts={"scorer.pt": scorer_f, "c1_gate.json": c1_f, "c3_candidates.json": c3_f},
            pipeline_config=cfg_cf_p,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="missing required artifacts.*c1_gate.json"):
        stage_release(
            out_dir=tmp_path / "rel_miss_c1",
            name="miss-c1",
            artifacts={"scorer.pt": scorer_f, "isophys.pt": iso_f, "c3_candidates.json": c3_f},
            pipeline_config=cfg_cf_p,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="missing required artifacts.*c3_candidates"):
        stage_release(
            out_dir=tmp_path / "rel_miss_c3",
            name="miss-c3",
            artifacts={"scorer.pt": scorer_f, "isophys.pt": iso_f, "c1_gate.json": c1_f},
            pipeline_config=cfg_cf_p,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="requires entrypoint"):
        stage_release(
            out_dir=tmp_path / "rel_bad_ep",
            name="bad-ep",
            entrypoint="casmi.pipeline.crossfit.serve",
            artifacts={"scorer.pt": scorer_f, "isophys.pt": iso_f, "c1_gate.json": c1_f, "c3_candidates.json": c3_f},
            pipeline_config=cfg_cf_p,
            repo=ROOT,
            live_tree=True,
        )

    with pytest.raises(ValueError, match="entrypoint is required"):
        stage_release(
            out_dir=tmp_path / "rel_no_ep",
            name="no-ep",
            artifacts={"scorer.pt": scorer_f},
            repo=ROOT,
            live_tree=True,
        )

    cfg_bag = PipelineConfig(stage1_kind="bag")
    cfg_bag_p = tmp_path / "cfg_bag.json"
    cfg_bag.save(cfg_bag_p)
    with pytest.raises(ValueError, match="bag_model.pt"):
        stage_release(
            out_dir=tmp_path / "rel_miss_bag",
            name="miss-bag",
            artifacts={"scorer.pt": scorer_f},
            pipeline_config=cfg_bag_p,
            repo=ROOT,
            live_tree=True,
        )

    cli_out = tmp_path / "rel_cli_bag"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/kaggle/stage_release.py"),
            "--out",
            str(cli_out),
            "--name",
            "cli-bag",
            "--pipeline-config",
            str(cfg_bag_p),
            "--artifact",
            f"bag_model.pt={bag_f}",
            "--live-tree",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    assert meta["entrypoint"] == "casmi.pipeline.crossfit.serve_unified"
    assert (cli_out / "artifacts" / PIPELINE_CONFIG_NAME).is_file()
    assert PipelineConfig.load(cli_out / "artifacts" / PIPELINE_CONFIG_NAME) == cfg_bag

    sentinel = cli_out / "keep_me.txt"
    sentinel.write_text("alive", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="artifact not found"):
        stage_release(
            out_dir=cli_out,
            name="no-wipe",
            entrypoint="casmi.pipeline.crossfit.serve",
            artifacts={"scorer.pt": tmp_path / "does_not_exist.pt"},
            repo=ROOT,
            live_tree=True,
        )
    assert sentinel.is_file()

    with pytest.raises(ValueError, match="requires pipeline_config.json"):
        stage_release(
            out_dir=tmp_path / "rel_unified_no_cfg",
            name="unified-no-cfg",
            entrypoint="casmi.pipeline.crossfit.serve_unified",
            artifacts={"scorer.pt": scorer_f},
            repo=ROOT,
            live_tree=True,
        )


def test_submit_duplicate_metric_keys_and_c1_extlib_consistency(tmp_path, monkeypatch):
    submit = _load_submit()

    assert submit._check_duplicate_metric_keys([("M1", "CCO;CCCO;CCCCO")]) == 0
    with pytest.raises(RuntimeError, match="duplicate canonical metric_key"):
        submit._check_duplicate_metric_keys([("M1", "CC(O)=CC(=O)C;CC(=O)CC(=O)C")])
    with pytest.raises(RuntimeError, match="duplicate canonical metric_key"):
        submit._check_duplicate_metric_keys([("M1", "C[C@H](O)F;C[C@@H](O)F")])
    rd_skel = submit._make_rd_skel()
    assert rd_skel is not None
    assert rd_skel("[Na]OC(=O)C") == rd_skel("[Na+].[O-]C(=O)C")
    with pytest.raises(RuntimeError, match="duplicate canonical metric_key"):
        submit._check_duplicate_metric_keys([("M1", "[Na]OC(=O)C;[Na+].[O-]C(=O)C")])

    mod_dir = tmp_path / "fake_dup_pkg"
    mod_dir.mkdir()
    (mod_dir / "fake_dup_serve.py").write_text(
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
                "ap.add_argument('--mode', default='dup')",
                "a = ap.parse_args()",
                "mids = list(dict.fromkeys(str(x) for x in pl.read_parquet(a.test)['molecule_id'].to_list()))",
                "with a.out.open('w', encoding='utf-8', newline='') as f:",
                "    w = csv.writer(f, lineterminator='\\n')",
                "    w.writerow(['molecule_id', 'smiles'])",
                "    for m in mids:",
                "        smi = 'CC(O)=CC(=O)C;CC(=O)CC(=O)C' if a.mode == 'dup' else 'CCO;CCCO'",
                "        w.writerow([m, smi])",
                "rep = {'n_queries': len(mids), 'n_fallbacks': 0}",
                "if a.mode == 'c1ext':",
                "    rep['has_c1_extlib'] = ('shard_0' in str(a.report))",
                "a.report.write_text(json.dumps(rep), encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", f"{mod_dir}:{ROOT / 'src'}")
    inp = tmp_path / "inp"
    inp.mkdir()
    test_p, sample_p = _write_test_and_sample(tmp_path)

    b_dup = inp / "rel_dup"
    stage_release(
        out_dir=b_dup,
        name="dup-mk",
        entrypoint="fake_dup_serve",
        artifacts={},
        serve_args=["--mode", "dup"],
        repo=ROOT,
        live_tree=True,
    )
    out_dup = tmp_path / "out_dup.csv"
    with pytest.raises(RuntimeError, match="duplicate canonical metric_key"):
        submit.run(
            input_root=inp,
            bundle=b_dup,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=out_dup,
            work_dir=tmp_path / "work_dup",
            full_rerun=True,
            gpus=0,
            shards=1,
        )
    assert not out_dup.exists()

    b_c1ext = inp / "rel_c1ext"
    stage_release(
        out_dir=b_c1ext,
        name="c1ext-mis",
        entrypoint="fake_dup_serve",
        artifacts={},
        serve_args=["--mode", "c1ext"],
        repo=ROOT,
        live_tree=True,
    )
    with pytest.raises(RuntimeError, match="inconsistent has_c1_extlib across shards"):
        submit.run(
            input_root=inp,
            bundle=b_c1ext,
            test_path=test_p,
            sample_csv=sample_p,
            out_csv=tmp_path / "out_c1ext.csv",
            work_dir=tmp_path / "work_c1ext",
            full_rerun=True,
            gpus=0,
            shards=2,
        )

    b_ok = inp / "rel_ok"
    stage_release(
        out_dir=b_ok,
        name="ok-mk",
        entrypoint="fake_dup_serve",
        artifacts={},
        serve_args=["--mode", "ok"],
        repo=ROOT,
        live_tree=True,
    )
    rep_ok = submit.run(
        input_root=inp,
        bundle=b_ok,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "out_ok.csv",
        work_dir=tmp_path / "work_ok",
        full_rerun=True,
        gpus=0,
        shards=1,
    )
    assert rep_ok["duplicate_metric_keys"] == 0


def test_check_duplicate_metric_keys_parallel_path_and_invalid_smiles() -> None:
    submit = _load_submit()
    uniq_smis = [f"{'C' * (i % 12 + 2)}O{'N' * (i // 12 % 6)}{'C' * (i // 72 % 8)}" for i in range(600)]
    clean_rows = [(f"M{r}", ";".join(uniq_smis[r * 6 : (r + 1) * 6])) for r in range(100)]
    assert submit._check_duplicate_metric_keys(clean_rows) == 0
    assert submit._check_duplicate_metric_keys([("M_BAD", "NOT_A_SMILES;NOT_A_SMILES")]) == 0
    dup_rows = [*clean_rows, ("M_DUP", "CC(O)=CC(=O)C;CC(=O)CC(=O)C")]
    with pytest.raises(RuntimeError, match="M_DUP"):
        submit._check_duplicate_metric_keys(dup_rows)
