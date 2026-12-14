from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import PROTON, formula_vector, metric_key, parse_formula
from casmi.models.inverse.bag import serve as bag_serve
from casmi.models.inverse.bag import smiles_score as bag_smi_score
from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.isophys import score as iso_score
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.isophys.model import IsoPhysModel
from casmi.models.writer import decode as writer_decode
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from casmi.pipeline.crossfit import catalogue, scorer
from casmi.pipeline.crossfit import inference as cf_inf
from casmi.pipeline.crossfit.inference import InferenceAssets
from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
from casmi.pipeline.crossfit.serve import _resolve_ident_path
from casmi.pipeline.crossfit.serve import serve as crossfit_serve
from scripts.kaggle import rehearse_release
from scripts.kaggle.rehearse_release import rehearse
from scripts.kaggle.stage_release import _checkpoint_strip_kind, stage_release

ROOT = Path(__file__).resolve().parents[2]


def _load_submit():
    spec = importlib.util.spec_from_file_location("casmi_unified_submit", ROOT / "kaggle/submit.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pack_m2(smi: str) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    return np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)


def _write_test_and_sample(base: Path) -> tuple[Path, Path]:
    rows = [
        {
            "molecule_id": "M1",
            "precursor_mz": 46.041865 + PROTON,
            "adduct": "[M+H]+",
            "ms2_mzs": [31.02, 45.03],
            "ms2_normalized_intensities": [0.4, 1.0],
            "collision_energy_ev": 20.0,
            "instrument_type": "timsTOF",
        },
        {
            "molecule_id": "M2",
            "precursor_mz": 60.057515 + PROTON,
            "adduct": "[M+H]+",
            "ms2_mzs": [43.02, 59.05],
            "ms2_normalized_intensities": [0.8, 1.0],
            "collision_energy_ev": 20.0,
            "instrument_type": "timsTOF",
        },
    ]
    test_p = base / "test.parquet"
    pl.DataFrame(rows).write_parquet(test_p)
    sample_p = base / "sample_submission.csv"
    with sample_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["M1", "CCO"])
        w.writerow(["M2", "CCO"])
    return test_p, sample_p


def _make_git_repo(repo: Path) -> None:
    (repo / "src/casmi/pipeline/crossfit").mkdir(parents=True, exist_ok=True)
    (repo / "src/casmi/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pipeline/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pipeline/crossfit/__init__.py").write_text("", encoding="utf-8")
    (repo / "src/casmi/pipeline/crossfit/serve_unified.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)


def _make_bag_ckpt_pair(adduct_names: list[str], *, ema_mode: str, include_prior: bool = False) -> dict:
    cfg = BagConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        d_embed=32,
        dropout=0.0,
        use_ret=False,
        n_fourier=8,
        n_adducts=len(adduct_names),
        mol_hidden=64,
        graph_d=64,
        graph_layers=2,
        graph_heads=4,
        cross_layers=1,
        cross_heads=4,
        cross_tokens=16,
        fragment_cuts=0,
        bits=True,
        formula=True,
    )
    torch.manual_seed(101)
    m_raw = BagModel(cfg).eval()
    torch.manual_seed(202)
    m_ema = BagModel(cfg).eval()
    with torch.no_grad():
        for p_raw, p_ema in zip(m_raw.parameters(), m_ema.parameters(), strict=True):
            p_ema.copy_(p_raw + 0.125)
    raw_sd = {k: v.detach().cpu().clone() for k, v in m_raw.state_dict().items()}
    ema_sd = {k: v.detach().cpu().clone() for k, v in m_ema.state_dict().items()}
    if ema_mode == "avg":
        ema_payload: dict = {"avg": [p.detach().cpu().clone() for p in m_ema.parameters() if p.requires_grad]}
    else:
        ema_payload = ema_sd
    payload: dict = {
        "config": {"model": asdict(cfg)},
        "model": raw_sd,
        "ema": ema_payload,
        "opts": [{"state": {i: torch.ones(1024, dtype=torch.float32) for i in range(8)}}],
        "recipe": {"lr": 1e-3, "epochs": 10},
        "adduct_names": list(adduct_names),
    }
    if include_prior:
        payload["prior"] = {
            "weight": [0.1] * len(catalogue.PRIOR),
            "bias": 0.0,
            "prior_names": list(catalogue.PRIOR),
        }
    return payload


def _make_isophys_ckpt_pair() -> dict:
    cfg = IsoPhysConfig(
        d_model=64,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        dropout=0.0,
        attn_pool_heads=2,
        d_pair=64,
        frag_layers=1,
        frag_heads=4,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        bilat_enabled=True,
        bilat_d=64,
        bilat_layers=1,
        bilat_heads=4,
        bilat_ffn_mult=2,
        bilat_dropout=0.0,
        bilat_p_obs=32,
        bilat_analog=False,
        eval_max_peaks=32,
    )
    torch.manual_seed(303)
    m_raw = IsoPhysModel(cfg).eval()
    torch.manual_seed(404)
    m_ema = IsoPhysModel(cfg).eval()
    with torch.no_grad():
        for p_raw, p_ema in zip(m_raw.parameters(), m_ema.parameters(), strict=True):
            p_ema.copy_(p_raw + 0.125)
    return {
        "config": asdict(cfg),
        "model": {k: v.detach().cpu().clone() for k, v in m_raw.state_dict().items()},
        "ema": {k: v.detach().cpu().clone() for k, v in m_ema.state_dict().items()},
        "opts": [{"state": {i: torch.ones(1024, dtype=torch.float32) for i in range(8)}}],
        "recipe": {"epochs": 12},
    }


def _make_writer_ckpt_pair(adduct_names: list[str]) -> dict:
    vocab = Vocab.default()
    cfg = WriterConfig(
        vocab=len(vocab),
        pad=vocab.pad,
        adducts=len(adduct_names),
        d=64,
        enc_layers=2,
        dec_layers=2,
        heads=4,
        ffn_mult=2,
        spectra=2,
        peaks=16,
        context=0,
        context_layers=1,
        max_len=24,
        annotated=False,
    )
    torch.manual_seed(505)
    m_raw = AnalogWriter(cfg, vocab).eval()
    torch.manual_seed(606)
    m_ema = AnalogWriter(cfg, vocab).eval()
    with torch.no_grad():
        for p_raw, p_ema in zip(m_raw.parameters(), m_ema.parameters(), strict=True):
            p_ema.copy_(p_raw + 0.125)
    return {
        "config": asdict(cfg),
        "model": {k: v.detach().cpu().clone() for k, v in m_raw.state_dict().items()},
        "ema_model": {k: v.detach().cpu().clone() for k, v in m_ema.state_dict().items()},
        "ema": {"avg": [p.detach().cpu().clone() for p in m_ema.parameters()]},
        "opts": [{"state": {i: torch.ones(1024, dtype=torch.float32) for i in range(8)}}],
        "recipe": {"lr": 3e-4},
        "vocab": vocab.tokens,
        "adduct_names": list(adduct_names),
    }


def _assert_state_dicts_bit_equal(sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor]) -> None:
    assert list(sd_a.keys()) == list(sd_b.keys())
    for k in sd_a:
        assert sd_a[k].dtype == sd_b[k].dtype, f"dtype mismatch for {k}"
        assert torch.equal(sd_a[k].cpu(), sd_b[k].cpu()), f"bit mismatch for {k}"


def test_per_shard_numba_cache_dir_isolation(tmp_path: Path, monkeypatch) -> None:
    submit = _load_submit()
    work = tmp_path / "work"
    base_env = {"PATH": "/usr/bin"}

    env0 = submit._apply_shard_env(base_env, n_shards=2, work_dir=work, shard_idx=0)
    env1 = submit._apply_shard_env(base_env, n_shards=2, work_dir=work, shard_idx=1)
    env_smoke = submit._apply_shard_env(base_env, n_shards=1, work_dir=work, shard_idx="smoke")
    env_none = submit._apply_shard_env(base_env, n_shards=2)

    assert env0["NUMBA_CACHE_DIR"] == str(work / "numba_cache_0")
    assert env0["CASMI_NUMBA_CACHE"] == str(work / "numba_cache_0")
    assert env1["NUMBA_CACHE_DIR"] == str(work / "numba_cache_1")
    assert env1["CASMI_NUMBA_CACHE"] == str(work / "numba_cache_1")
    assert env_smoke["NUMBA_CACHE_DIR"] == str(work / "numba_cache_smoke")
    assert env_smoke["CASMI_NUMBA_CACHE"] == str(work / "numba_cache_smoke")
    assert env0["NUMBA_CACHE_DIR"] != env1["NUMBA_CACHE_DIR"]
    assert env0["CASMI_NUMBA_CACHE"] != env1["CASMI_NUMBA_CACHE"]
    assert (work / "numba_cache_0").is_dir()
    assert (work / "numba_cache_1").is_dir()
    assert (work / "numba_cache_smoke").is_dir()
    assert "NUMBA_CACHE_DIR" not in env_none
    assert "CASMI_NUMBA_CACHE" not in env_none

    monkeypatch.setenv("CASMI_FORCE_FP16", "1")
    monkeypatch.setenv("CASMI_FORCE_STAGE_GPU", "1")
    b_off = submit._base_env(tmp_path, None, force_fp16=False, force_stage_gpu=False)
    assert "CASMI_FORCE_FP16" not in b_off
    assert "CASMI_FORCE_STAGE_GPU" not in b_off
    b_on = submit._base_env(tmp_path, None, force_fp16=True, force_stage_gpu=True)
    assert b_on["CASMI_FORCE_FP16"] == "1"
    assert b_on["CASMI_FORCE_STAGE_GPU"] == "1"
    monkeypatch.delenv("CASMI_FORCE_FP16")
    monkeypatch.delenv("CASMI_FORCE_STAGE_GPU")

    mod_dir = tmp_path / "fake_numba_pkg"
    mod_dir.mkdir()
    (mod_dir / "fake_numba_serve.py").write_text(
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
                "a = ap.parse_args()",
                "mids = list(dict.fromkeys(str(x) for x in pl.read_parquet(a.test)['molecule_id'].to_list()))",
                "with a.out.open('w', encoding='utf-8', newline='') as f:",
                "    w = csv.writer(f, lineterminator='\\n')",
                "    w.writerow(['molecule_id', 'smiles'])",
                "    for m in mids:",
                "        w.writerow([m, 'CCO'])",
                "rep = {",
                "    'n_queries': len(mids),",
                "    'n_fallbacks': 0,",
                "    'numba_cache_dir': os.environ.get('NUMBA_CACHE_DIR'),",
                "    'casmi_numba_cache': os.environ.get('CASMI_NUMBA_CACHE'),",
                "}",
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
    bundle = inp / "rel_numba"
    stage_release(
        out_dir=bundle,
        name="numba-iso",
        entrypoint="fake_numba_serve",
        artifacts={},
        repo=ROOT,
        live_tree=True,
    )
    run_work = tmp_path / "run_work"
    submit.run(
        input_root=inp,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "out.csv",
        work_dir=run_work,
        full_rerun=True,
        gpus=0,
        shards=2,
    )
    rep0 = json.loads((run_work / "shard_0.json").read_text(encoding="utf-8"))
    rep1 = json.loads((run_work / "shard_1.json").read_text(encoding="utf-8"))
    assert rep0["numba_cache_dir"] == str(run_work / "numba_cache_0")
    assert rep0["casmi_numba_cache"] == str(run_work / "numba_cache_0")
    assert rep1["numba_cache_dir"] == str(run_work / "numba_cache_1")
    assert rep1["casmi_numba_cache"] == str(run_work / "numba_cache_1")

    smoke_work = tmp_path / "smoke_work"
    stale_smoke = smoke_work / "numba_cache_smoke" / "stale.nbc"
    stale_smoke.parent.mkdir(parents=True)
    stale_smoke.write_bytes(b"stale")
    rep_sm = submit.run(
        input_root=inp,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "smoke_out.csv",
        work_dir=smoke_work,
        full_rerun=False,
        gpus=0,
    )
    assert not stale_smoke.exists()
    assert rep_sm["report"]["numba_cache_dir"] == str(smoke_work / "numba_cache_smoke")
    assert rep_sm["report"]["casmi_numba_cache"] == str(smoke_work / "numba_cache_smoke")


def test_force_stage_gpu_env_forces_low_vram_mode(monkeypatch) -> None:
    cfg_auto = PipelineConfig(stage_gpu_models="auto", iso_pair_budget=400_000)
    cfg_false = PipelineConfig(stage_gpu_models="false", iso_pair_budget=400_000)
    cfg_small = PipelineConfig(stage_gpu_models="auto", iso_pair_budget=100_000)
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")

    class _FakeProps:
        total_memory = 48 * (1024**3)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _FakeProps())

    monkeypatch.delenv("CASMI_FORCE_STAGE_GPU", raising=False)
    assert cf_inf._is_low_vram_cuda(cuda_dev) is False
    assert cf_inf._should_stage_gpu(cfg_auto, cuda_dev) is False
    assert cf_inf._effective_iso_pair_budget(cfg_auto, cuda_dev) == 400_000

    for val in ("1", "true", "YES", " True "):
        monkeypatch.setenv("CASMI_FORCE_STAGE_GPU", val)
        assert cf_inf._is_low_vram_cuda(cuda_dev) is True
        assert cf_inf._should_stage_gpu(cfg_auto, cuda_dev) is True
        assert cf_inf._should_stage_gpu(cfg_false, cuda_dev) is False
        assert cf_inf._effective_iso_pair_budget(cfg_auto, cuda_dev) == 250_000
        assert cf_inf._effective_iso_pair_budget(cfg_small, cuda_dev) == 100_000
        assert cf_inf._is_low_vram_cuda(cpu_dev) is False
        assert cf_inf._should_stage_gpu(cfg_auto, cpu_dev) is False
        assert cf_inf._effective_iso_pair_budget(cfg_auto, cpu_dev) == 400_000

    monkeypatch.setenv("CASMI_FORCE_STAGE_GPU", "0")
    assert cf_inf._is_low_vram_cuda(cuda_dev) is False
    assert cf_inf._should_stage_gpu(cfg_auto, cuda_dev) is False
    assert cf_inf._effective_iso_pair_budget(cfg_auto, cuda_dev) == 400_000


def test_submit_telemetry_consistency_and_rehearse_vram_and_projection(tmp_path: Path, monkeypatch) -> None:
    submit = _load_submit()
    mod_dir = tmp_path / "fake_tel_pkg"
    mod_dir.mkdir()
    (mod_dir / "fake_tel_serve.py").write_text(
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
                "ap.add_argument('--mismatch', default='')",
                "a = ap.parse_args()",
                "mids = list(dict.fromkeys(str(x) for x in pl.read_parquet(a.test)['molecule_id'].to_list()))",
                "with a.out.open('w', encoding='utf-8', newline='') as f:",
                "    w = csv.writer(f, lineterminator='\\n')",
                "    w.writerow(['molecule_id', 'smiles'])",
                "    for m in mids:",
                "        w.writerow([m, 'CCO'])",
                "is_s0 = ('shard_0' in str(a.report))",
                "rep = {",
                "    'n_queries': len(mids),",
                "    'n_fallbacks': 0,",
                "    'has_c1_massbank2026': True,",
                "    'has_c3_writer': True,",
                "    'n_bag_models': 2,",
                "    'n_iso_models': 2,",
                "    'c3_mode': 'online',",
                "    'staged_gpu_models': os.environ.get('CASMI_FORCE_STAGE_GPU') == '1',",
                "    'peak_cuda_allocated_mb': None if is_s0 else 6144.2,",
                "    'cuda_peak_alloc_mb': 5120.5,",
                "    'peak_cuda_reserved_mb': None if is_s0 else 11200.5,",
                "    'cuda_peak_reserved_mb': 9000.0,",
                "    'elapsed_s': 1.25 if is_s0 else 1.50,",
                "    'iso_skipped_deadline': False if is_s0 else True,",
                "    'c3_online_stats': {'n_gated': len(mids), 'n_scored_total': 10},",
                "}",
                "if a.mismatch == 'has_c1_massbank2026':",
                "    rep['has_c1_massbank2026'] = is_s0",
                "elif a.mismatch == 'has_c3_writer':",
                "    rep['has_c3_writer'] = is_s0",
                "elif a.mismatch == 'n_bag_models':",
                "    rep['n_bag_models'] = 2 if is_s0 else 1",
                "elif a.mismatch == 'n_iso_models':",
                "    rep['n_iso_models'] = 2 if is_s0 else 1",
                "elif a.mismatch == 'c3_mode':",
                "    rep['c3_mode'] = 'online' if is_s0 else 'static'",
                "elif a.mismatch == 'staged_gpu_models':",
                "    rep['staged_gpu_models'] = is_s0",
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

    bundle_ok = inp / "rel_tel_ok"
    stage_release(
        out_dir=bundle_ok,
        name="tel-ok",
        entrypoint="fake_tel_serve",
        artifacts={},
        repo=ROOT,
        live_tree=True,
    )
    rep_ok = submit.run(
        input_root=inp,
        bundle=bundle_ok,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "out_ok.csv",
        work_dir=tmp_path / "work_ok",
        full_rerun=True,
        gpus=0,
        shards=2,
        force_stage_gpu=True,
    )
    assert rep_ok["peak_cuda_allocated_mb"] == pytest.approx(6144.2)
    assert rep_ok["peak_cuda_reserved_mb"] == pytest.approx(11200.5)
    assert len(rep_ok["shard_reports"]) == 2
    sr0, sr1 = rep_ok["shard_reports"]
    assert sr0["has_c1_massbank2026"] is True
    assert sr0["has_c3_writer"] is True
    assert sr0["n_bag_models"] == 2
    assert sr0["n_iso_models"] == 2
    assert sr0["c3_mode"] == "online"
    assert sr0["staged_gpu_models"] is True
    assert sr0["peak_cuda_allocated_mb"] == pytest.approx(5120.5)
    assert sr0["peak_cuda_reserved_mb"] == pytest.approx(9000.0)
    assert sr0["predict_elapsed_s"] == pytest.approx(1.25)
    assert sr0["iso_skipped_deadline"] is False
    assert sr1["iso_skipped_deadline"] is True
    assert sr0["c3_online_stats"] == {"n_gated": 1, "n_scored_total": 10}

    for field in (
        "has_c1_massbank2026",
        "has_c3_writer",
        "n_bag_models",
        "n_iso_models",
        "c3_mode",
        "staged_gpu_models",
    ):
        b_mis = inp / f"rel_mis_{field}"
        stage_release(
            out_dir=b_mis,
            name=f"mis-{field}",
            entrypoint="fake_tel_serve",
            artifacts={},
            serve_args=["--mismatch", field],
            repo=ROOT,
            live_tree=True,
        )
        with pytest.raises(RuntimeError, match=f"inconsistent {field} across shards"):
            submit.run(
                input_root=inp,
                bundle=b_mis,
                test_path=test_p,
                sample_csv=sample_p,
                out_csv=tmp_path / f"out_{field}.csv",
                work_dir=tmp_path / f"work_{field}",
                full_rerun=True,
                gpus=0,
                shards=2,
            )

    seen_force_stage: list[bool] = []

    def _make_fake_submit(fake_rep: dict):
        class _FakeSubmit:
            _read_sample_ids = staticmethod(submit._read_sample_ids)
            _read_pred_csv = staticmethod(submit._read_pred_csv)
            _visible_gpus = staticmethod(submit._visible_gpus)

            @staticmethod
            def run(**kw):
                seen_force_stage.append(bool(kw.get("force_stage_gpu")))
                out_csv = kw["out_csv"]
                out_csv.parent.mkdir(parents=True, exist_ok=True)
                out_csv.write_text("molecule_id,smiles\nM1,CCO\nM2,CCO\n", encoding="utf-8")
                return dict(fake_rep)

        return _FakeSubmit

    base_rep = {
        "shards": 2,
        "visible_gpus": 2,
        "scored_queries": 400,
        "fallback_rate": 0.0,
        "degraded_queries": 0,
        "setup_s": 12.0,
        "max_shard_elapsed_s": 120.0,
        "parent_rss_mb": 512.0,
        "peak_shard_rss_mb": 2048.0,
        "shard_reports": [
            {
                "shard": 0,
                "elapsed_s": 110.0,
                "predict_elapsed_s": 30.0,
                "peak_cuda_reserved_mb": 11500.0,
            },
            {
                "shard": 1,
                "elapsed_s": 120.0,
                "predict_elapsed_s": 35.0,
                "peak_cuda_reserved_mb": 13500.0,
            },
        ],
    }
    monkeypatch.setattr(rehearse_release, "_load_submit", lambda: _make_fake_submit(base_rep))
    summary = rehearse(
        input_root=inp,
        bundle=bundle_ok,
        test_path=test_p,
        sample_csv=sample_p,
        shards=2,
        gpus=2,
        cpus=None,
        t4_gpu_factor=3.0,
        target_queries=10000,
        max_projected_hours=6.5,
        max_rss_gb=22.0,
        max_vram_mb=14000.0,
    )
    assert seen_force_stage == [True]
    assert summary["passed"] is True
    assert summary["force_stage_gpu"] is True
    assert summary["load_s"] == pytest.approx(85.0)
    assert summary["max_predict_elapsed_s"] == pytest.approx(35.0)
    assert summary["peak_cuda_reserved_mb"] == pytest.approx(13500.0)
    expected_s = 12.0 + 85.0 + 35.0 * 3.0 * (10000 / 400)
    assert summary["projected_target_hours"] == pytest.approx(round(expected_s / 3600.0, 3))

    over_vram_rep = dict(base_rep)
    over_vram_rep["shard_reports"] = [
        {"shard": 0, "elapsed_s": 110.0, "predict_elapsed_s": 30.0, "peak_cuda_reserved_mb": 12000.0},
        {"shard": 1, "elapsed_s": 120.0, "predict_elapsed_s": 35.0, "peak_cuda_reserved_mb": 14500.5},
    ]
    monkeypatch.setattr(rehearse_release, "_load_submit", lambda: _make_fake_submit(over_vram_rep))
    with pytest.raises(RuntimeError, match=r"rehearsal gate FAILED:.*14500\.5 MB exceeds T4 limit 14000\.0 MB"):
        rehearse(
            input_root=inp,
            bundle=bundle_ok,
            test_path=test_p,
            sample_csv=sample_p,
            shards=2,
            gpus=2,
            cpus=None,
            t4_gpu_factor=3.0,
            target_queries=10000,
            max_projected_hours=6.5,
            max_rss_gb=22.0,
            max_vram_mb=14000.0,
        )

    fallback_rep = dict(base_rep)
    fallback_rep["shard_reports"] = [
        {"shard": 0, "elapsed_s": 110.0, "peak_cuda_reserved_mb": 1000.0},
        {"shard": 1, "elapsed_s": 120.0, "peak_cuda_reserved_mb": 1000.0},
    ]
    monkeypatch.setattr(rehearse_release, "_load_submit", lambda: _make_fake_submit(fallback_rep))
    summary_fb = rehearse(
        input_root=inp,
        bundle=bundle_ok,
        test_path=test_p,
        sample_csv=sample_p,
        shards=2,
        gpus=2,
        cpus=None,
        force_stage_gpu=False,
        t4_gpu_factor=3.0,
        target_queries=10000,
        max_projected_hours=10.0,
        max_rss_gb=22.0,
        max_vram_mb=14000.0,
    )
    assert seen_force_stage[-1] is False
    assert summary_fb["load_s"] is None
    assert summary_fb["max_predict_elapsed_s"] is None
    expected_old_s = 12.0 + 120.0 * 3.0 * (10000 / 400)
    assert summary_fb["projected_target_hours"] == pytest.approx(round(expected_old_s / 3600.0, 3))
    assert summary_fb["projection_valid"] is True

    cold_stress_rep = dict(base_rep)
    cold_stress_rep["shards"] = 1
    cold_stress_rep["visible_gpus"] = 1
    cold_stress_rep["scored_queries"] = 8
    cold_stress_rep["max_shard_elapsed_s"] = 293.841
    cold_stress_rep["shard_reports"] = [
        {
            "shard": 0,
            "elapsed_s": 293.841,
            "load_elapsed_s": 152.983,
            "predict_elapsed_s": 140.856,
            "peak_cuda_allocated_mb": 3392.1,
            "peak_cuda_reserved_mb": 3870.0,
            "c3_online_stats": {"n_gated": 2, "elapsed_s": 33.461},
        }
    ]
    bundle_stress = tmp_path / "bundle_stress"
    (bundle_stress / "artifacts").mkdir(parents=True)
    cfg_s = json.dumps({"schema": "casmi.pipeline.v1", "c3_gate_c1_max": 0.35}) + "\n"
    (bundle_stress / "artifacts/pipeline_config.json").write_text(cfg_s, encoding="utf-8")
    (bundle_stress / "casmi-release.json").write_text(
        json.dumps({"files": {"artifacts/pipeline_config.json": {"bytes": len(cfg_s), "sha256": "0" * 64}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(rehearse_release, "_load_submit", lambda: _make_fake_submit(cold_stress_rep))
    summary_cs = rehearse(
        input_root=inp,
        bundle=bundle_stress,
        test_path=test_p,
        sample_csv=sample_p,
        shards=1,
        gpus=1,
        cpus=None,
        max_queries=8,
        t4_gpu_factor=3.0,
        target_queries=10000,
        max_projected_hours=9.0,
        max_rss_gb=22.0,
        max_vram_mb=14000.0,
        c3_stress_c1_max=1.0,
        min_c3_triggered=1,
    )
    assert summary_cs["passed"] is True
    assert summary_cs["c3_stress_mode"] is True
    assert summary_cs["projection_valid"] is False
    assert summary_cs["projected_target_hours"] is None
    assert summary_cs["raw_projected_target_hours"] > 100.0
    assert summary_cs["startup_s"] == pytest.approx(12.0 + 152.985, abs=1e-3)
    assert summary_cs["steady_state_s_per_query"] == pytest.approx(round(140.856 / 8.0, 4))
    assert "c3_stress_mode" in summary_cs["projection_skip_reason"]
    assert "cold_smoke_n=8<64" in summary_cs["projection_skip_reason"]

    summary_cold_only = rehearse(
        input_root=inp,
        bundle=bundle_ok,
        test_path=test_p,
        sample_csv=sample_p,
        shards=1,
        gpus=1,
        cpus=None,
        max_queries=8,
        t4_gpu_factor=3.0,
        target_queries=10000,
        max_projected_hours=9.0,
        max_rss_gb=22.0,
        max_vram_mb=14000.0,
    )
    assert summary_cold_only["passed"] is True
    assert summary_cold_only["projection_valid"] is False
    assert summary_cold_only["projection_skip_reason"] == "cold_smoke_n=8<64"

    with pytest.raises(RuntimeError, match="c3_triggered 2 is below required minimum 3"):
        rehearse(
            input_root=inp,
            bundle=bundle_stress,
            test_path=test_p,
            sample_csv=sample_p,
            shards=1,
            gpus=1,
            cpus=None,
            c3_stress_c1_max=1.0,
            min_c3_triggered=3,
        )

    over_time_rep = dict(base_rep)
    over_time_rep["shard_reports"] = [
        {"shard": 0, "elapsed_s": 400.0, "load_elapsed_s": 50.0, "predict_elapsed_s": 350.0, "peak_cuda_reserved_mb": 4000.0},
        {"shard": 1, "elapsed_s": 400.0, "load_elapsed_s": 50.0, "predict_elapsed_s": 350.0, "peak_cuda_reserved_mb": 4000.0},
    ]
    monkeypatch.setattr(rehearse_release, "_load_submit", lambda: _make_fake_submit(over_time_rep))
    with pytest.raises(RuntimeError, match=r"projected 10000-query time .* exceeds limit 6\.50h"):
        rehearse(
            input_root=inp,
            bundle=bundle_ok,
            test_path=test_p,
            sample_csv=sample_p,
            shards=2,
            gpus=2,
            cpus=None,
            max_projected_hours=6.5,
        )


def test_stage_release_isophys_analog_v3_s2v6_ckpts_and_c3_gate(tmp_path: Path) -> None:
    from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig
    from scripts.kaggle import stage_release as sr

    iso_an_dir = tmp_path / "isophys_analog_v3.mmap"
    iso_an_dir.mkdir()
    for fn in sr._ISOPHYS_ANALOG_MMAP_FILES:
        (iso_an_dir / fn).write_bytes(b"isophys_analog_idx_v1\n" if fn == "schema.txt" else b"\x00")
    bag_p = tmp_path / "bag.pt"
    iso_p = tmp_path / "iso.pt"
    s2_0 = tmp_path / "s2_0.pt"
    s2_1 = tmp_path / "s2_1.pt"
    c1_p = tmp_path / "c1_gate.json"
    c3g_p = tmp_path / "c3_gate.json"
    pr_p = tmp_path / "prior_f0.json"
    for p in (bag_p, iso_p, s2_0, s2_1):
        p.write_bytes(b"ckpt")
    c1_p.write_text(json.dumps({"feature_names": ["s1"], "mean": [0.5], "spread": [0.1], "weight": [1.0], "bias": 0.0}), encoding="utf-8")
    c3g_p.write_text(json.dumps({"bias": -1.0, "w_delta_iso": 1.0}), encoding="utf-8")
    pr_p.write_text(json.dumps({"mean": [0.0], "spread": [1.0], "weight": [1.0]}), encoding="utf-8")
    cfg_p = tmp_path / "pipeline_config.json"
    PipelineConfig(
        stage1_kind="bag",
        use_isophys=True,
        use_c1_gate=True,
        use_c3=False,
        alpha_prior=0.25,
    ).save(cfg_p)

    out_dir = tmp_path / "staged_v3"
    manifest = sr.stage_release(
        out_dir=out_dir,
        name="slot3-test",
        pipeline_config=cfg_p,
        bag_ckpts=[bag_p],
        iso_ckpts=[iso_p],
        isophys_analog_idx=iso_an_dir,
        s2v6_ckpts=[s2_0, s2_1],
        c3_gate=c3g_p,
        artifacts={"c1_gate.json": c1_p, "prior_f0.json": pr_p},
        pipeline_overrides={"mass_soft_ppm": 5.0},
        live_tree=True,
    )
    files = manifest["files"]
    assert "artifacts/isophys_analog_idx.mmap/wl2_hashes.npy" in files
    assert "artifacts/isophys_analog_idx.mmap/skel.npy" in files
    assert "artifacts/s2v6_f0.pt" in files and "artifacts/s2v6_f1.pt" in files
    assert "artifacts/c3_gate.json" in files
    staged_cfg = PipelineConfig.load(out_dir / "artifacts/pipeline_config.json")
    assert staged_cfg.s2v6_ckpts == ("s2v6_f0.pt", "s2v6_f1.pt")
    assert staged_cfg.mass_soft_ppm == pytest.approx(5.0)

    bad_c3g = tmp_path / "bad_c3_gate.json"
    bad_c3g.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="c3_gate must be a JSON object"):
        sr.stage_release(
            out_dir=tmp_path / "staged_bad",
            name="slot3-bad",
            pipeline_config=cfg_p,
            bag_ckpts=[bag_p],
            iso_ckpts=[iso_p],
            c3_gate=bad_c3g,
            artifacts={"c1_gate.json": c1_p, "prior_f0.json": pr_p},
            live_tree=True,
        )


def test_stage_release_strip_checkpoints_massbank_raw_and_prior_validation(tmp_path: Path) -> None:
    submit = _load_submit()
    repo = tmp_path / "repo"
    _make_git_repo(repo)
    raw_mb_dir = repo / "data/raw/massbank_2026"
    raw_mb_dir.mkdir(parents=True)
    raw_mb = raw_mb_dir / "massbank_2026_11_netnew_ms2_hr.parquet"
    raw_mb.write_bytes(b"raw_massbank_2026_payload")
    ext_mb_dir = repo / "data/external/massbank_2026_11"
    ext_mb_dir.mkdir(parents=True)
    (ext_mb_dir / "massbank_2026_11_netnew_ms2_hr.parquet").write_bytes(b"ext_fallback_payload")

    adduct_names = ["[M+H]+", "[M-H]-"]
    bag_avg_p = tmp_path / "src_bag_avg.pt"
    bag_dict_p = tmp_path / "src_bag_dict.pt"
    iso_p = tmp_path / "src_iso.pt"
    writer_p = tmp_path / "src_writer.pt"
    gate_p = tmp_path / "c1_gate.json"
    gate_p.write_text("{}", encoding="utf-8")

    bag_avg_payload = _make_bag_ckpt_pair(adduct_names, ema_mode="avg", include_prior=False)
    bag_dict_payload = _make_bag_ckpt_pair(adduct_names, ema_mode="dict", include_prior=False)
    iso_payload = _make_isophys_ckpt_pair()
    writer_payload = _make_writer_ckpt_pair(adduct_names)

    torch.save(bag_avg_payload, bag_avg_p)
    torch.save(bag_dict_payload, bag_dict_p)
    torch.save(iso_payload, iso_p)
    torch.save(writer_payload, writer_p)

    cfg_prior = PipelineConfig(
        stage1_kind="bag",
        alpha_prior=0.75,
        use_isophys=True,
        use_c1_gate=True,
        use_c1_extlib=True,
        use_c1_massbank2026=True,
        c3_mode="online",
    )
    cfg_prior_p = tmp_path / "cfg_prior.json"
    cfg_prior.save(cfg_prior_p)

    with pytest.raises(ValueError, match=r"prior_f0\.json"):
        stage_release(
            out_dir=tmp_path / "rel_no_prior",
            name="no-prior",
            artifacts={"c1_gate.json": gate_p},
            pipeline_config=cfg_prior_p,
            bag_ckpts=[bag_avg_p],
            iso_ckpts=[iso_p],
            c3_writer_ckpt=writer_p,
            allow_missing_c3_vocab=True,
            repo=repo,
            live_tree=True,
        )

    prior_json_p = tmp_path / "prior_f0.json"
    prior_json_p.write_text(
        json.dumps({"weight": [0.1] * len(catalogue.PRIOR), "bias": 0.0, "prior_names": list(catalogue.PRIOR)}),
        encoding="utf-8",
    )

    bundle_stripped = tmp_path / "rel_stripped"
    manifest_s = stage_release(
        out_dir=bundle_stripped,
        name="stripped-test",
        artifacts={"c1_gate.json": gate_p, "prior_f0.json": prior_json_p},
        pipeline_config=cfg_prior_p,
        bag_ckpts=[bag_avg_p, bag_dict_p],
        iso_ckpts=[iso_p],
        c3_writer_ckpt=writer_p,
        allow_missing_c3_vocab=True,
        repo=repo,
        live_tree=True,
        strip_checkpoints=True,
    )
    assert submit.verify_bundle(bundle_stripped)["name"] == "stripped-test"
    assert "artifacts/massbank_2026_11_netnew_ms2_hr.parquet" in manifest_s["files"]
    assert (bundle_stripped / "artifacts/massbank_2026_11_netnew_ms2_hr.parquet").read_bytes() == b"raw_massbank_2026_payload"

    dev = torch.device("cpu")
    for orig_p, staged_rel in (
        (bag_avg_p, "artifacts/bag_f0.pt"),
        (bag_dict_p, "artifacts/bag_f1.pt"),
    ):
        staged_p = bundle_stripped / staged_rel
        assert staged_p.stat().st_size < orig_p.stat().st_size * 0.55
        raw_ckpt = torch.load(staged_p, map_location="cpu", weights_only=False)
        for bad_k in ("ema", "ema_model", "opts", "recipe"):
            assert bad_k not in raw_ckpt
        m_orig, _, adds_orig, pr_orig = bag_serve.load_bag_checkpoint(orig_p, dev)
        m_strip, _, adds_strip, pr_strip = bag_serve.load_bag_checkpoint(staged_p, dev)
        assert adds_orig == adds_strip and pr_orig == pr_strip
        _assert_state_dicts_bit_equal(m_orig.state_dict(), m_strip.state_dict())
        orig_raw_w = torch.load(orig_p, map_location="cpu", weights_only=False)["model"]
        strip_sd = m_strip.state_dict()
        for pk, p in m_orig.named_parameters():
            if p.numel() > 0:
                assert not torch.equal(orig_raw_w[pk], strip_sd[pk]), f"EMA not folded for {pk}"

    staged_iso = bundle_stripped / "artifacts/iso_f0.pt"
    assert staged_iso.stat().st_size < iso_p.stat().st_size * 0.55
    raw_iso = torch.load(staged_iso, map_location="cpu", weights_only=False)
    for bad_k in ("ema", "ema_model", "opts", "recipe"):
        assert bad_k not in raw_iso
    iso_orig = iso_score.load_isophys_checkpoint(iso_p, dev, use_ema=True)
    iso_strip = iso_score.load_isophys_checkpoint(staged_iso, dev, use_ema=True)
    _assert_state_dicts_bit_equal(iso_orig.state_dict(), iso_strip.state_dict())
    iso_strip_sd = iso_strip.state_dict()
    for pk, p in iso_orig.named_parameters():
        if p.numel() > 0:
            assert not torch.equal(iso_payload["model"][pk], iso_strip_sd[pk]), f"EMA not folded for {pk}"

    staged_writer = bundle_stripped / "artifacts/c3_writer.pt"
    assert staged_writer.stat().st_size < writer_p.stat().st_size * 0.50
    raw_writer = torch.load(staged_writer, map_location="cpu", weights_only=False)
    for bad_k in ("ema", "ema_model", "opts", "recipe"):
        assert bad_k not in raw_writer
    w_orig, v_orig, _ = writer_decode.load_writer_checkpoint(writer_p, dev, use_ema=True)
    w_strip, v_strip, _ = writer_decode.load_writer_checkpoint(staged_writer, dev, use_ema=True)
    assert v_orig.tokens == v_strip.tokens
    _assert_state_dicts_bit_equal(w_orig.state_dict(), w_strip.state_dict())
    w_strip_sd = w_strip.state_dict()
    for pk, p in w_orig.named_parameters():
        if p.numel() > 0:
            assert not torch.equal(writer_payload["model"][pk], w_strip_sd[pk]), f"EMA not folded for {pk}"

    bundle_unstripped = tmp_path / "rel_unstripped"
    stage_release(
        out_dir=bundle_unstripped,
        name="unstripped-test",
        artifacts={"c1_gate.json": gate_p, "prior.json": prior_json_p},
        pipeline_config=cfg_prior_p,
        bag_ckpts=[bag_avg_p],
        iso_ckpts=[iso_p],
        c3_writer_ckpt=writer_p,
        allow_missing_c3_vocab=True,
        repo=repo,
        live_tree=True,
        strip_checkpoints=False,
    )
    assert (bundle_unstripped / "artifacts/bag_f0.pt").stat().st_size == bag_avg_p.stat().st_size

    bag_emb_p = tmp_path / "src_bag_emb.pt"
    torch.save(_make_bag_ckpt_pair(adduct_names, ema_mode="avg", include_prior=True), bag_emb_p)
    bundle_emb = tmp_path / "rel_emb_prior"
    stage_release(
        out_dir=bundle_emb,
        name="emb-prior",
        artifacts={"c1_gate.json": gate_p},
        pipeline_config=cfg_prior_p,
        bag_ckpts=[bag_emb_p],
        iso_ckpts=[iso_p],
        c3_writer_ckpt=writer_p,
        allow_missing_c3_vocab=True,
        repo=repo,
        live_tree=True,
        strip_checkpoints=True,
    )
    loaded_emb = torch.load(bundle_emb / "artifacts/bag_f0.pt", map_location="cpu", weights_only=False)
    assert "prior" in loaded_emb and loaded_emb["prior"] is not None

    cfg_cf_no_iso = PipelineConfig(stage1_kind="crossfit", use_isophys=False, c3_mode="off")
    assert _checkpoint_strip_kind("bag_extra.pt", cfg_cf_no_iso) is None
    assert _checkpoint_strip_kind("iso_extra.pt", cfg_cf_no_iso) is None
    assert _checkpoint_strip_kind("isophys.pt", cfg_cf_no_iso) is None
    assert _checkpoint_strip_kind("c3_writer.pt", cfg_cf_no_iso) is None
    cfg_online_auto = PipelineConfig(stage1_kind="bag", use_isophys=False, c3_mode="online", c3_writer_ckpt="auto")
    assert _checkpoint_strip_kind("c3_writer.pt", cfg_online_auto) == "writer"
    assert _checkpoint_strip_kind("iso_unused.pt", cfg_online_auto) is None
    assert _checkpoint_strip_kind("bag_unused.pt", cfg_online_auto) is None
    assert _checkpoint_strip_kind("bag_model.pt", cfg_online_auto) == "bag"


def test_catalogue_ident_fallback_and_cross_root_store_key_lookup(tmp_path: Path) -> None:
    enol = "CC(O)=CC(=O)C"
    normal = "CCCO"
    smis = [normal, enol]
    masses = [float(Descriptors.ExactMolWt(Chem.MolFromSmiles(s))) for s in smis]
    order = sorted(range(len(smis)), key=lambda i: (masses[i], i))
    smis_o = [smis[i] for i in order]
    masses_o = np.asarray([masses[i] for i in order], dtype=np.float64)
    forms_o = np.vstack(
        [
            formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)))).astype(np.int16)
            for s in smis_o
        ]
    )
    fp_arr = np.vstack([_pack_m2(s) for s in smis_o]).astype(np.uint64)
    ik14s = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in smis_o]
    raw_b = [s.encode("ascii") for s in smis_o]
    s_off = np.r_[0, np.cumsum([len(x) for x in raw_b])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(raw_b), dtype=np.uint8)

    static_root = tmp_path / "kaggle_input"
    store_dir = static_root / "casmi-isomers-index"
    old_cat_dir = static_root / "crossfit-catalogue-v1"
    extlib_dir = static_root / "casmi-crossfit-extlib-v1"
    shard_root = static_root / "inverse_shards"
    shard0 = shard_root / "shard-000"
    for d in (store_dir, old_cat_dir, extlib_dir, shard0):
        d.mkdir(parents=True)

    np.save(store_dir / "fp.npy", fp_arr)
    np.save(store_dir / "group_off.npy", np.arange(len(smis_o) + 1, dtype=np.int64))
    np.save(store_dir / "group_mass.npy", masses_o)
    np.save(store_dir / "group_formula.npy", forms_o)
    np.save(store_dir / "smiles_heap.npy", s_heap)
    np.save(store_dir / "smiles_off.npy", s_off)
    np.save(store_dir / "db_row.npy", np.arange(len(smis_o), dtype=np.int64))
    np.save(store_dir / "ik14.npy", np.asarray([k.encode("ascii") for k in ik14s], dtype="|S14"))
    (store_dir / "meta.json").write_text(json.dumps({"build": "harden-cat-1", "rows": len(smis_o)}), encoding="utf-8")

    ident_arr = np.arange(len(smis_o), dtype=np.uint64)
    np.save(old_cat_dir / "ident.npy", ident_arr)

    enol_idx = smis_o.index(enol)
    enol_mk = str(metric_key(enol))
    np.save(extlib_dir / "key_rows.npy", np.array([enol_idx], dtype=np.int64))
    np.save(extlib_dir / "key.npy", np.asarray([enol_mk.encode("ascii")], dtype="|S14"))

    mem = bag_smi_score.InMemoryMolecules.from_smiles(smis_o, workers=1, need_graphs=True)
    np.save(shard0 / "fp_off.npy", mem._fp_off.astype(np.int64))
    np.save(shard0 / "fp_idx.npy", mem._fp_idx.astype(np.uint16))
    np.save(shard0 / "fp_val.npy", mem._fp_val.astype(np.uint8))
    np.save(shard0 / "graph_off.npy", mem._g_off.astype(np.int64))
    np.save(shard0 / "graph_idx.npy", mem._g_data.astype(np.uint8))
    (shard_root / "casmi-inverse-catalogue.json").write_text(json.dumps({"shards": 1}), encoding="utf-8")

    bundle = tmp_path / "bundle"
    art_dir = bundle / "artifacts"
    staged_cat = art_dir / "catalogue"
    staged_cat.mkdir(parents=True)
    np.save(staged_cat / "prior.npy", np.zeros((len(smis_o), len(catalogue.PRIOR)), dtype=np.float16))
    np.save(staged_cat / "ext_fp.npy", np.zeros((0, 32), dtype=np.uint64))
    np.save(staged_cat / "ext_formula.npy", np.zeros((0, 16), dtype=np.int16))
    np.save(staged_cat / "ext_mass.npy", np.zeros((0,), dtype=np.float64))
    np.save(staged_cat / "ext_ok.npy", np.zeros((0,), dtype=bool))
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
    ).write_parquet(staged_cat / "ext.parquet")
    (staged_cat / "manifest.json").write_text(
        json.dumps(
            {
                "store_build": "harden-cat-1",
                "store_rows": len(smis_o),
                "extension_rows": 0,
                "prior": list(catalogue.PRIOR),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        catalogue.Catalogue(store=store_dir, directory=staged_cat)

    bad_ident_len = tmp_path / "bad_ident_len.npy"
    np.save(bad_ident_len, np.arange(len(smis_o) + 1, dtype=np.uint64))
    with pytest.raises(ValueError, match="ident.npy shape"):
        catalogue.Catalogue(store=store_dir, directory=staged_cat, ident_path=bad_ident_len)

    bad_ident_2d = tmp_path / "bad_ident_2d.npy"
    np.save(bad_ident_2d, np.zeros((len(smis_o), 1), dtype=np.uint64))
    with pytest.raises(ValueError, match="ident.npy shape"):
        catalogue.Catalogue(store=store_dir, directory=staged_cat, ident_path=bad_ident_2d)

    override_art = tmp_path / "override_art"
    override_sub = override_art / "nested"
    override_sub.mkdir(parents=True)
    np.save(override_sub / "ident.npy", ident_arr)
    resolved_id = _resolve_ident_path(store_dir, staged_cat, [override_art, static_root])
    assert resolved_id == override_sub / "ident.npy"

    cat_ok = catalogue.Catalogue(store=store_dir, directory=staged_cat, ident_path=old_cat_dir / "ident.npy")
    np.testing.assert_array_equal(cat_ok.ident[:], ident_arr)

    s_ik, s_kr, s_k, ext_k = cf_inf._load_store_key_lookup(store_dir, cat_ok)
    assert s_ik is not None and s_kr is None and s_k is None and ext_k == []

    s_ik2, s_kr2, s_k2, _ = cf_inf._load_store_key_lookup(store_dir, cat_ok, roots=[art_dir, static_root])
    assert s_ik2 is not None and s_kr2 is not None and s_k2 is not None
    assert s_kr2.tolist() == [enol_idx]

    split_root = tmp_path / "split_root"
    (split_root / "dir_a").mkdir(parents=True)
    (split_root / "dir_b").mkdir(parents=True)
    np.save(split_root / "dir_a/key_rows.npy", np.array([enol_idx], dtype=np.int64))
    np.save(split_root / "dir_b/key.npy", np.asarray([enol_mk.encode("ascii")], dtype="|S14"))
    _, split_kr, split_k, _ = cf_inf._load_store_key_lookup(store_dir, cat_ok, roots=[split_root])
    assert split_kr is None and split_k is None

    oob_root = tmp_path / "oob_root"
    oob_root.mkdir()
    np.save(oob_root / "key_rows.npy", np.array([len(smis_o)], dtype=np.int64))
    np.save(oob_root / "key.npy", np.asarray([enol_mk.encode("ascii")], dtype="|S14"))
    with pytest.raises(ValueError, match="out of range"):
        cf_inf._load_store_key_lookup(store_dir, cat_ok, roots=[oob_root])

    bad_ik_store = tmp_path / "bad_ik_store"
    bad_ik_store.mkdir()
    np.save(bad_ik_store / "ik14.npy", np.asarray([b"A" * 14] * (len(smis_o) + 2), dtype="|S14"))
    with pytest.raises(ValueError, match="ik14.npy shape"):
        cf_inf._load_store_key_lookup(bad_ik_store, cat_ok)

    cfg_s = scorer.Config(width=32, layers=1, heads=2, embed=16, candidate_width=32, frequencies=8, dropout=0.0)
    m_s = scorer.Scorer(cfg_s)
    torch.save(
        {
            "config": m_s.describe(),
            "model": m_s.state_dict(),
            "adduct_vocab": {"[M+H]+": 6, "[M-H]-": 19},
            "prior_names": list(catalogue.PRIOR),
            "prior": scorer.Prior(len(catalogue.PRIOR)).state_dict(),
        },
        art_dir / "scorer.pt",
    )
    assets_cf = InferenceAssets.load(
        bundle,
        static_root,
        PipelineConfig(stage1_kind="crossfit", hidden_electron_shift="false"),
        device_name="cpu",
        strict=True,
    )
    assert assets_cf.store_key_rows is not None and assets_cf.store_key is not None
    decoded = cf_inf._decode_row_keys(
        np.array([0, 1], dtype=np.int64),
        np.array([False, False], dtype=np.bool_),
        smis_o,
        assets_cf,
    )
    assert decoded == [str(metric_key(smis_o[0])), str(metric_key(smis_o[1]))]

    test_p = tmp_path / "t_cf.parquet"
    pl.DataFrame(
        [
            {
                "molecule_id": "Q1",
                "precursor_mz": masses_o[0] + PROTON,
                "adduct": "[M+H]+",
                "ms2_mzs": [31.02, 43.02],
                "ms2_normalized_intensities": [0.5, 1.0],
                "collision_energy_ev": 20.0,
                "instrument_type": "timsTOF",
            }
        ]
    ).write_parquet(test_p)
    rep_cf = crossfit_serve(
        bundle,
        static_root,
        test_p,
        tmp_path / "cf_out.csv",
        tmp_path / "cf_rep.json",
        strict=True,
        device_name="cpu",
    )
    assert rep_cf["n_queries"] == 1 and rep_cf["n_fallbacks"] == 0

    bag_bundle = tmp_path / "bag_bundle"
    bag_art = bag_bundle / "artifacts"
    bag_art.mkdir(parents=True)
    shutil.copytree(staged_cat, bag_art / "catalogue")
    torch.save(_make_bag_ckpt_pair(["[M+H]+", "[M-H]-"], ema_mode="avg", include_prior=False), bag_art / "bag_model.pt")
    (bag_art / "prior.json").write_text(
        json.dumps({"weight": [0.1] * len(catalogue.PRIOR), "bias": 0.0, "prior_names": list(catalogue.PRIOR)}),
        encoding="utf-8",
    )
    assets_bag = InferenceAssets.load(
        bag_bundle,
        static_root,
        PipelineConfig(stage1_kind="bag", alpha_prior=0.5, hidden_electron_shift="false"),
        device_name="cpu",
        strict=True,
    )
    assert assets_bag.bag_prior is not None
    assert assets_bag.store_key_rows is not None and assets_bag.store_key is not None
    np.testing.assert_array_equal(assets_bag.cat.ident[:], ident_arr)
