from __future__ import annotations

import csv
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import polars as pl
import pytest
import torch

from casmi.models.inverse.bag.model import BagConfig, BagModel
from casmi.models.writer.model import AnalogWriter, WriterConfig
from casmi.models.writer.vocab import Vocab
from scripts.kaggle import rehearse_release
from scripts.kaggle.stage_release import _strip_checkpoint_file, stage_release

ROOT = Path(__file__).resolve().parents[2]


def _load_mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_interactive_submit_cli_and_error_patterns(tmp_path: Path) -> None:
    isub = _load_mod("casmi_interactive_submit", "scripts/kaggle/interactive_submit.py")
    kdir = tmp_path / "kdir"
    kdir.mkdir()
    (kdir / "kernel-metadata.json").write_text(
        json.dumps({"id": "marvintmb/casmi-s2-test", "code_file": "submit.py"}),
        encoding="utf-8",
    )
    args = isub.parse_args(["--push-dir", str(kdir), "--push-only"])
    assert args.owner == "marvintmb"
    assert args.slug == "casmi-s2-test"
    assert args.push_only is True
    assert args.cancel_queued is True

    args2 = isub.parse_args(["casmi-s2-test", "--no-cancel-queued", "--submit", "-m", "msg"])
    assert args2.cancel_queued is False
    assert args2.submit is True

    banner = (
        "An error occurred while committing kernel: ConcurrencyViolation "
        "Sequence number must match Draft record: KernelId=152184525, ExpectedSequence=24, ActualSequence=22"
    )
    assert isub.COMMIT_ERROR_RE.search(banner) is not None
    assert isub.CONCURRENCY_RE.search(banner) is not None
    assert isub.CONCURRENCY_RE.search("Failed to save draft.") is not None


def test_submit_predict_vs_load_elapsed_and_instrument_sharding(tmp_path: Path, monkeypatch) -> None:
    submit = _load_mod("casmi_submit_mod", "kaggle/submit.py")

    env = submit._base_env(tmp_path, None)
    assert env["CASMI_RECOMPILE_FAIL"] == "0"
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    rows = []
    sample_ids = []
    for i in range(16):
        mid = f"M{i:02d}"
        sample_ids.append(mid)
        rows.append(
            {
                "molecule_id": mid,
                "precursor_mz": 100.0 + i * 10.0,
                "instrument_type": "timsTOF" if i < 8 else "Orbitrap",
            }
        )
    df = pl.DataFrame(rows)
    groups, missing = submit._build_shard_groups(df, sample_ids, 2)
    assert missing == []
    assert len(groups) == 2
    inst_by_id = {r["molecule_id"]: r["instrument_type"] for r in rows}
    for g in groups:
        counts = {"timsTOF": 0, "Orbitrap": 0}
        for mid in g:
            counts[inst_by_id[mid]] += 1
        assert counts["timsTOF"] == 4
        assert counts["Orbitrap"] == 4

    mod_dir = tmp_path / "fake_timing_pkg"
    mod_dir.mkdir()
    (mod_dir / "fake_timing_serve.py").write_text(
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
                "is_s0 = ('shard_0' in str(a.report))",
                "rep = {",
                "    'n_queries': len(mids),",
                "    'n_fallbacks': 0,",
                "    'load_elapsed_s': 80.0,",
                "    'predict_elapsed_s': 20.0,",
                "    'elapsed_s': 100.0,",
                "    'resolved_electron_shift': is_s0,",
                "    'electron_shift_by_instrument': {'timsTOF': is_s0},",
                "    'electron_shift_support_by_instrument': {'timsTOF': 8},",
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
    test_p = tmp_path / "test.parquet"
    df.write_parquet(test_p)
    sample_p = tmp_path / "sample_submission.csv"
    with sample_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["molecule_id", "smiles"])
        for mid in sample_ids:
            w.writerow([mid, "CCO"])
    bundle = inp / "rel_timing"
    stage_release(
        out_dir=bundle,
        name="timing-test",
        entrypoint="fake_timing_serve",
        artifacts={},
        repo=ROOT,
        live_tree=True,
    )
    rep = submit.run(
        input_root=inp,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        out_csv=tmp_path / "out.csv",
        work_dir=tmp_path / "work",
        full_rerun=True,
        gpus=0,
        shards=2,
    )
    assert rep["shard_reports"][0]["predict_elapsed_s"] == pytest.approx(20.0)
    assert rep["shard_reports"][0]["load_elapsed_s"] == pytest.approx(80.0)
    assert "electron_shift_warnings" in rep
    assert any("timsTOF" in w for w in rep["electron_shift_warnings"])

    monkeypatch.setattr(
        rehearse_release,
        "_load_submit",
        lambda: type(
            "_FakeSub",
            (),
            {
                "run": staticmethod(
                    lambda **kw: (
                        kw["out_csv"].write_text(
                            "molecule_id,smiles\n" + "\n".join(f"{m},CCO" for m in sample_ids) + "\n",
                            encoding="utf-8",
                        ),
                        {
                            "shards": 2,
                            "visible_gpus": 2,
                            "scored_queries": 400,
                            "fallback_rate": 0.0,
                            "degraded_queries": 0,
                            "setup_s": 10.0,
                            "max_shard_elapsed_s": 100.0,
                            "parent_rss_mb": 200.0,
                            "peak_shard_rss_mb": 1024.0,
                            "shard_reports": [
                                {"shard": 0, "elapsed_s": 100.0, "load_elapsed_s": 80.0, "predict_elapsed_s": 20.0},
                                {"shard": 1, "elapsed_s": 100.0, "load_elapsed_s": 80.0, "predict_elapsed_s": 20.0},
                            ],
                        },
                    )[1]
                ),
                "_read_sample_ids": staticmethod(submit._read_sample_ids),
                "_read_pred_csv": staticmethod(submit._read_pred_csv),
                "_visible_gpus": staticmethod(lambda _g: ["0", "1"]),
            },
        ),
    )
    summary = rehearse_release.rehearse(
        input_root=inp,
        bundle=bundle,
        test_path=test_p,
        sample_csv=sample_p,
        shards=2,
        gpus=2,
        target_queries=10000,
        t4_gpu_factor=3.0,
        max_projected_hours=6.5,
    )
    assert summary["load_s"] == pytest.approx(80.0)
    assert summary["max_predict_elapsed_s"] == pytest.approx(20.0)
    assert summary["projected_target_hours"] == pytest.approx(round((10.0 + 80.0 + 20.0 * 3.0 * 25.0) / 3600.0, 3))


def test_strip_checkpoint_preserves_struct_nbrs_and_rejects_unknown_bag_keys(tmp_path: Path) -> None:
    vocab = Vocab.default()
    wcfg = WriterConfig(
        vocab=len(vocab),
        pad=vocab.pad,
        adducts=2,
        d=32,
        enc_layers=1,
        dec_layers=1,
        heads=2,
        ffn_mult=2,
        spectra=2,
        peaks=8,
        context=0,
        context_layers=1,
        max_len=16,
        annotated=False,
    )
    wmodel = AnalogWriter(wcfg, vocab).eval()
    w_src = tmp_path / "writer_v4.pt"
    w_dst = tmp_path / "writer_v4_stripped.pt"
    torch.save(
        {
            "config": asdict(wcfg),
            "model": wmodel.state_dict(),
            "ema_model": wmodel.state_dict(),
            "recipe": {"use_synth": False, "use_struct_nbrs": True, "lr": 1e-4},
            "vocab": vocab.tokens,
            "adduct_names": ["[M+H]+", "[M-H]-"],
        },
        w_src,
    )
    _strip_checkpoint_file(w_src, w_dst, "writer", ROOT)
    stripped = torch.load(w_dst, map_location="cpu", weights_only=False)
    assert stripped["recipe"] == {"use_synth": False, "use_struct_nbrs": True}
    assert "ema_model" not in stripped

    bcfg = BagConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_embed=16,
        dropout=0.0,
        use_ret=False,
        n_fourier=4,
        n_adducts=2,
        mol_hidden=32,
        graph_d=32,
        graph_layers=1,
        graph_heads=2,
        cross_layers=1,
        cross_heads=2,
        cross_tokens=8,
        fragment_cuts=0,
    )
    bmodel = BagModel(bcfg).eval()
    bad_rec = asdict(bcfg)
    bad_rec["future_v10_field"] = True
    b_src = tmp_path / "bag_bad.pt"
    torch.save(
        {
            "config": {"model": bad_rec},
            "model": bmodel.state_dict(),
            "ema": {"avg": [p.detach().cpu().clone() for p in bmodel.parameters() if p.requires_grad]},
        },
        b_src,
    )
    with pytest.raises(ValueError, match="unsupported BagConfig fields.*future_v10_field"):
        _strip_checkpoint_file(b_src, tmp_path / "bag_out.pt", "bag", ROOT)
