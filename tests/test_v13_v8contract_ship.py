"""Unit & safety-gate tests for `v13-v8contract-cleanlib` Kaggle shipping, `--commit-stub`, and FAIL-CLOSED Stage-B."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def v13_kernel():
    return _load_module(
        "casmi_arm_v13_v8contract_ship_mod",
        REPO / "kaggle/v13_v8contract/casmi_arm_v13_v8contract.py",
    )


@pytest.fixture(scope="module")
def builder_mod():
    return _load_module(
        "build_kaggle_release_v13_ship_mod",
        REPO / "scripts/v8_release/build_kaggle_release.py",
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(bundle_root: Path) -> dict[str, dict[str, object]]:
    files: dict[str, dict[str, object]] = {}
    for f in sorted(bundle_root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(bundle_root).as_posix()
        if rel in {"casmi-release.json", "dataset-metadata.json"}:
            continue
        raw = f.read_bytes()
        files[rel] = {"bytes": len(raw), "sha256": _sha256_bytes(raw)}
    (bundle_root / "casmi-release.json").write_text(
        json.dumps({"format": "casmi-release-v1", "files": files}, indent=2, sort_keys=True) + "\n"
    )
    return files


def _build_synthetic_v13_input(
    root: Path,
    *,
    v13_kernel,
    monkeypatch: pytest.MonkeyPatch | None = None,
    include_v7: bool = True,
    include_runtime: bool = True,
    include_slot_fill_in_delta: bool = True,
    include_slot_fill_in_writer: bool = True,
    header_overrides: dict | None = None,
    stage_script_text: str | None = None,
) -> dict[str, object]:
    """Build a complete synthetic `/kaggle/input`-like tree for `v13-v8contract-cleanlib`."""
    comp = root / "competition"
    comp.mkdir(parents=True)
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"PAR1-synthetic-v13-visible-test-bytes")
    test_sha = _sha256_bytes(raw_test.read_bytes())
    test_sz = raw_test.stat().st_size

    raw_sample = comp / "sample_submission.csv"
    with raw_sample.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["MOL_0001", "CCO;CCO"])
        w.writerow(["MOL_0002", "CCO;CCO"])
        w.writerow(["MOL_0003", "CCO;CCO"])
    sample_sha = _sha256_bytes(raw_sample.read_bytes())
    sample_sz = raw_sample.stat().st_size

    if monkeypatch is not None:
        monkeypatch.setattr(v13_kernel, "VISIBLE_TEST_SHA256", test_sha)
        monkeypatch.setattr(v13_kernel, "VISIBLE_TEST_BYTES", test_sz)
        monkeypatch.setattr(v13_kernel, "VISIBLE_SAMPLE_SHA256", sample_sha)
        monkeypatch.setattr(v13_kernel, "VISIBLE_SAMPLE_BYTES", sample_sz)

    raw_assets = root / "casmi-assets"
    (raw_assets / "wheels").mkdir(parents=True)
    (raw_assets / "data/db").mkdir(parents=True)
    (raw_assets / "casmi-assets.json").write_text(json.dumps({"format": "casmi-assets-v1"}))
    (raw_assets / "wheels/dummy-0.1-py3-none-any.whl").write_bytes(b"whl")
    (raw_assets / "data/db/structures.parquet").write_bytes(b"db")
    _write_manifest(raw_assets)

    raw_overlay = root / "casmi-overlay"
    (raw_overlay / "src/casmi").mkdir(parents=True)
    (raw_overlay / "src/casmi/__init__.py").write_text("")
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "ranker"}))

    raw_writer = root / "casmi-writer"
    (raw_writer / "src/casmi").mkdir(parents=True)
    (raw_writer / "src/casmi/__init__.py").write_text("")
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
    (raw_writer / "w1.py").write_text("print('stage-a')\n")
    if include_slot_fill_in_writer:
        (raw_writer / "slot_fill.json").write_text('{"weights": {}}\n')
    writer_manifest = _write_manifest(raw_writer)

    runtime_marker = None
    rt_manifest_count = 0
    if include_runtime:
        raw_rt = root / "casmi-torch-site"
        raw_rt.mkdir()
        (raw_rt / "site.tar").write_bytes(b"torch-site")
        runtime_marker = raw_rt / v13_kernel.RUNTIME
        runtime_marker.write_text(json.dumps({"packages": {"torch": "2.6.0"}, "site": "site.tar"}))
        rt_manifest_count = len(_write_manifest(raw_rt))

    raw_v8 = root / "casmi-v13-v8contract"
    (raw_v8 / "src/casmi").mkdir(parents=True)
    (raw_v8 / "src/casmi/__init__.py").write_text("")
    (raw_v8 / "scripts/v8_release").mkdir(parents=True)
    real_stage_src = (
        stage_script_text
        if stage_script_text is not None
        else (REPO / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8")
    )
    (raw_v8 / "scripts/v8_release/run_v8_stage.py").write_text(real_stage_src, encoding="utf-8")
    (raw_v8 / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("print('serve')\n", encoding="utf-8")
    real_bundle = (REPO / "configs/v13_v8contract_cleanlib_bundle.json").read_text(encoding="utf-8")
    (raw_v8 / "model_bundle.json").write_text(real_bundle, encoding="utf-8")
    if include_slot_fill_in_delta:
        (raw_v8 / "slot_fill.json").write_text('{"weights": {}}\n', encoding="utf-8")

    for rel in (
        "fwd45/ema_fixed.pt",
        "fwd5/ema_best.pt",
        "fwd6b/ema_best.pt",
        "e2e_v2/best.pt",
        "tc_v3/ema_best.pt",
    ):
        p = raw_v8 / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"ckpt-{rel}".encode())

    v8_header: dict[str, object] = {
        "format": "casmi-v8-release-delta-v1",
        "bundle_name": "full5_22_18_12_8_40_v8arm2",
        "bundle_version": "v13-v8contract-cleanlib-v1",
        "bundle_relpath": "model_bundle.json",
        "slot_fill_weights_relpath": "slot_fill.json" if include_slot_fill_in_delta else None,
        "zero_nist": True,
        "zero_pc_sids": True,
        "no_fwd40": True,
        "fwd5_latent_ce": True,
        "e2e_tta_mode": "fast_v1",
        "e2e_v2_tta_mode": "fast_v2_step_e3_nan",
        "e2e_max_candidates": 64,
        "e2e_anchor": 16,
        "max_scans": 16,
        "top_k": 64,
        "fwd45_relpath": "fwd45/ema_fixed.pt",
        "fwd5_relpath": "fwd5/ema_best.pt",
        "fwd6_relpath": "fwd6b/ema_best.pt",
        "e2e_v2_relpath": "e2e_v2/best.pt",
        "tc_v3_relpath": "tc_v3/ema_best.pt",
        "commit_stub": {
            "enabled": True,
            "test_sha256": test_sha,
            "sample_sha256": sample_sha,
        },
    }
    if header_overrides:
        v8_header.update(header_overrides)
    (raw_v8 / v13_kernel.V8_RELEASE).write_text(json.dumps(v8_header, indent=2, sort_keys=True) + "\n")
    v8_manifest = _write_manifest(raw_v8)

    v7_marker = None
    if include_v7:
        raw_v7 = root / "casmi-package-v7"
        raw_v7.mkdir()
        v7_files: dict[str, dict[str, object]] = {}
        for rel in v13_kernel.V7_NEEDED:
            p = raw_v7 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = f"v7-{rel}".encode()
            p.write_bytes(payload)
            v7_files[rel] = {"bytes": len(payload), "sha256": _sha256_bytes(payload)}
        v7_marker = raw_v7 / v13_kernel.V7_PACKAGE
        v7_marker.write_text(json.dumps({"format": "casmi-c3-v7", "files": v7_files}))

    return {
        "raw_test": raw_test,
        "raw_sample": raw_sample,
        "raw_assets": raw_assets,
        "raw_overlay": raw_overlay,
        "raw_writer": raw_writer,
        "raw_v8": raw_v8,
        "v8_header": v8_header,
        "v7_marker": v7_marker,
        "runtime_marker": runtime_marker,
        "test_sha": test_sha,
        "sample_sha": sample_sha,
        "v8_manifest_count": len(v8_manifest),
        "writer_manifest_count": len(writer_manifest),
        "runtime_manifest_count": rt_manifest_count,
    }


def test_default_commit_stub_only_and_parse_rerun_flag(v13_kernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """Quota guard defaults to DEFAULT_COMMIT_STUB_ONLY=True, SIGALRM(60), strict _parse_rerun_flag."""
    assert v13_kernel.DEFAULT_COMMIT_STUB_ONLY is True
    assert v13_kernel.COMMIT_STUB_DEADLINE_S == 60
    monkeypatch.delenv(v13_kernel.COMMIT_STUB_REQUIRED_ENV, raising=False)
    assert v13_kernel._parse_commit_stub_required_flag() is True

    monkeypatch.delenv(v13_kernel.RERUN, raising=False)
    assert v13_kernel._parse_rerun_flag() is False
    monkeypatch.setenv(v13_kernel.RERUN, "")
    assert v13_kernel._parse_rerun_flag() is False

    for good in ("1", "true", "True", "TRUE", "yes", "YES"):
        monkeypatch.setenv(v13_kernel.RERUN, good)
        assert v13_kernel._parse_rerun_flag() is True

    for bad in ("0", "false", "False", "no", "bogus"):
        monkeypatch.setenv(v13_kernel.RERUN, bad)
        with pytest.raises(ValueError, match="ambiguous"):
            v13_kernel._parse_rerun_flag()


def test_commit_stub_main_end_to_end_under_2s(
    tmp_path: Path, v13_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end commit-stub via main() completes in <2s, skips heavy install/inference, emits 1x CCO."""
    in_root = tmp_path / "input"
    work_root = tmp_path / "work"
    tree_root = tmp_path / "tree"
    env = _build_synthetic_v13_input(in_root, v13_kernel=v13_kernel, monkeypatch=monkeypatch)

    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(v13_kernel, "INPUT", in_root)
    monkeypatch.setattr(v13_kernel, "WORK", work_root)
    monkeypatch.setattr(v13_kernel, "TREE", tree_root)
    v13_kernel._FIND_CACHE.clear()

    fake_cuda = {
        "probe": "nvidia-smi",
        "available": True,
        "device_count": 2,
        "devices": [
            {"index": 0, "name": "Tesla T4", "vram_gib": 14.74},
            {"index": 1, "name": "Tesla T4", "vram_gib": 14.74},
        ],
    }

    t0 = time.monotonic()
    with (
        mock.patch.object(v13_kernel, "install_runtime", side_effect=AssertionError("MUST NOT install_runtime in stub")),
        mock.patch.object(v13_kernel, "run_v8_release_stage", side_effect=AssertionError("MUST NOT run Stage-B in stub")),
        mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=fake_cuda),
    ):
        v13_kernel.main()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"commit_stub took {elapsed:.2f}s (expected < 2.0s)"

    sub_out = work_root / "submission.csv"
    rec_out = work_root / "commit_stub_receipt.json"
    assert sub_out.is_file() and rec_out.is_file()
    assert sub_out.read_text(encoding="utf-8").splitlines() == [
        "molecule_id,smiles",
        "MOL_0001,CCO",
        "MOL_0002,CCO",
        "MOL_0003,CCO",
    ]
    rec = json.loads(rec_out.read_text())
    assert rec["stub_active"] is True
    assert rec["submission_rows"] == 3
    assert len(rec["checkpoints_verified"]) == 5
    assert "--no-fwd40" in rec["cli_flags_verified"]
    assert "--fwd5-latent-ce" in rec["cli_flags_verified"]
    assert "--fwd6-ckpt" in rec["cli_flags_verified"]
    assert "--e2e-v2-ckpt" in rec["cli_flags_verified"]
    assert "--tc-v3-ckpt" in rec["cli_flags_verified"]
    assert rec["v8_manifest_files"] == env["v8_manifest_count"]


def test_commit_stub_missing_files_and_tampering_fail_fast(
    tmp_path: Path, v13_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing checkpoint, missing slot_fill.json, tampered control file, or bad bundle fails fast."""
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    def _call(env_d, out_d):
        monkeypatch.setattr(v13_kernel, "INPUT", env_d["raw_test"].parents[1])
        v13_kernel._FIND_CACHE.clear()
        return v13_kernel.run_commit_stub_preflight(
            raw_test=env_d["raw_test"],
            raw_sample=env_d["raw_sample"],
            raw_assets=env_d["raw_assets"],
            raw_overlay=env_d["raw_overlay"],
            raw_writer=env_d["raw_writer"],
            raw_v8=env_d["raw_v8"],
            v8_header=env_d["v8_header"],
            v7_marker=env_d["v7_marker"],
            runtime_marker=env_d["runtime_marker"],
            out_dir=out_d,
            stub_required=True,
        )

    # 1. Missing slot_fill.json everywhere -> FileNotFoundError
    e1 = _build_synthetic_v13_input(
        tmp_path / "c1",
        v13_kernel=v13_kernel,
        monkeypatch=monkeypatch,
        include_slot_fill_in_delta=False,
        include_slot_fill_in_writer=False,
    )
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match="slot_fill\\.json"
    ):
        _call(e1, tmp_path / "o1")

    # 2. Missing any of the 5 v13 checkpoints -> FileNotFoundError
    e2 = _build_synthetic_v13_input(tmp_path / "c2", v13_kernel=v13_kernel, monkeypatch=monkeypatch)
    (e2["raw_v8"] / "fwd6b/ema_best.pt").unlink()  # type: ignore[operator]
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match="fwd6_relpath"
    ):
        _call(e2, tmp_path / "o2")

    # 3. Same-size tampered control file (model_bundle.json SHA-256 check) -> ValueError
    e3 = _build_synthetic_v13_input(tmp_path / "c3", v13_kernel=v13_kernel, monkeypatch=monkeypatch)
    bp = e3["raw_v8"] / "model_bundle.json"  # type: ignore[operator]
    raw_b = bp.read_text(encoding="utf-8")
    assert "v13-v8contract-cleanlib-v1" in raw_b
    bp.write_text(raw_b.replace("v13-v8contract-cleanlib-v1", "v13-v8contract-cleanlib-XX"), encoding="utf-8")
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="sha_mismatch"
    ):
        _call(e3, tmp_path / "o3")

    # 4. Missing v8 header when DEFAULT_COMMIT_STUB_ONLY=True -> FileNotFoundError (never burns quota!)
    e4 = _build_synthetic_v13_input(tmp_path / "c4", v13_kernel=v13_kernel, monkeypatch=monkeypatch)
    e4["raw_v8"] = None
    e4["v8_header"] = None
    with pytest.raises(FileNotFoundError, match="header is missing"):
        _call(e4, tmp_path / "o4")

    # 5. 1x GPU rejected on Kaggle Batch profile
    e5 = _build_synthetic_v13_input(tmp_path / "c5", v13_kernel=v13_kernel, monkeypatch=monkeypatch)
    one_t4 = {"probe": "nvidia-smi", "available": True, "device_count": 1, "devices": [{"index": 0, "name": "Tesla T4", "vram_gib": 14.74}]}
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=one_t4), pytest.raises(
        RuntimeError, match="2xT4"
    ):
        _call(e5, tmp_path / "o5")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)


def test_commit_stub_bad_cli_flag_and_value_fail_fast(
    tmp_path: Path, v13_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real parse-only argparse check catches unknown CLI flags, bad choices, and bad numeric types."""
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    # (a) Older staged run_v8_stage.py missing --fwd6-ckpt -> rejected!
    older_src = (REPO / "scripts/v8_release/run_v8_stage.py").read_text(encoding="utf-8").replace(
        '"--fwd6-ckpt"', '"--removed-fwd6-ckpt"'
    )
    e1 = _build_synthetic_v13_input(
        tmp_path / "bad_flag",
        v13_kernel=v13_kernel,
        monkeypatch=monkeypatch,
        stage_script_text=older_src,
    )
    monkeypatch.setattr(v13_kernel, "INPUT", e1["raw_test"].parents[1])
    v13_kernel._FIND_CACHE.clear()
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="unsupported CLI flag.*--fwd6-ckpt"
    ):
        v13_kernel.run_commit_stub_preflight(
            raw_test=e1["raw_test"],
            raw_sample=e1["raw_sample"],
            raw_assets=e1["raw_assets"],
            raw_overlay=e1["raw_overlay"],
            raw_writer=e1["raw_writer"],
            raw_v8=e1["raw_v8"],
            v8_header=e1["v8_header"],
            v7_marker=e1["v7_marker"],
            runtime_marker=e1["runtime_marker"],
            out_dir=tmp_path / "o1",
            stub_required=True,
        )

    # (b) Invalid choice value for --e2e-v2-tta-mode -> rejected!
    e2 = _build_synthetic_v13_input(
        tmp_path / "bad_choice",
        v13_kernel=v13_kernel,
        monkeypatch=monkeypatch,
        header_overrides={"e2e_v2_tta_mode": "bogus_tta_mode"},
    )
    monkeypatch.setattr(v13_kernel, "INPUT", e2["raw_test"].parents[1])
    v13_kernel._FIND_CACHE.clear()
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="argparse rejected.*invalid choice.*bogus_tta_mode"
    ):
        v13_kernel.run_commit_stub_preflight(
            raw_test=e2["raw_test"],
            raw_sample=e2["raw_sample"],
            raw_assets=e2["raw_assets"],
            raw_overlay=e2["raw_overlay"],
            raw_writer=e2["raw_writer"],
            raw_v8=e2["raw_v8"],
            v8_header=e2["v8_header"],
            v7_marker=e2["v7_marker"],
            runtime_marker=e2["runtime_marker"],
            out_dir=tmp_path / "o2",
            stub_required=True,
        )

    # (c) Invalid int value for --top-k -> rejected!
    e3 = _build_synthetic_v13_input(
        tmp_path / "bad_int",
        v13_kernel=v13_kernel,
        monkeypatch=monkeypatch,
        header_overrides={"top_k": "not_an_int"},
    )
    monkeypatch.setattr(v13_kernel, "INPUT", e3["raw_test"].parents[1])
    v13_kernel._FIND_CACHE.clear()
    with mock.patch.object(v13_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="argparse rejected.*invalid int value"
    ):
        v13_kernel.run_commit_stub_preflight(
            raw_test=e3["raw_test"],
            raw_sample=e3["raw_sample"],
            raw_assets=e3["raw_assets"],
            raw_overlay=e3["raw_overlay"],
            raw_writer=e3["raw_writer"],
            raw_v8=e3["raw_v8"],
            v8_header=e3["v8_header"],
            v7_marker=e3["v7_marker"],
            runtime_marker=e3["runtime_marker"],
            out_dir=tmp_path / "o3",
            stub_required=True,
        )


def test_fail_closed_stage_b_publication_on_real_rerun(
    tmp_path: Path, v13_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FAIL-CLOSED Stage-B: missing receipt, nan_scores>0, dup_keys>0, or digest mismatch NEVER publishes submission.csv."""
    v8_work = tmp_path / "v8_work"
    (v8_work / "out").mkdir(parents=True)
    out_csv = tmp_path / "working/submission.csv"
    ledger = tmp_path / "ledger.jsonl"

    csv_bytes = b"molecule_id,smiles\nMOL_1,CCO\n"
    cand_csv = v8_work / "out/submission.csv"
    cand_csv.write_bytes(csv_bytes)
    csv_sha = _sha256_bytes(csv_bytes)
    csv_len = len(csv_bytes)

    # 1. Missing v8_stage_receipt.json -> raises, out_csv NOT created
    with pytest.raises(FileNotFoundError, match="missing required receipt"):
        v13_kernel.validate_and_publish_stage_b(v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True)
    assert not out_csv.exists()

    # 2. nan_scores > 0 -> raises, out_csv NOT created
    rec_p = v8_work / "v8_stage_receipt.json"
    rec_p.write_text(
        json.dumps(
            {
                "wall_s": 10.0,
                "devices": "0,1",
                "receipt": {"nan_scores": 3},
                "submission": {"rows": 1, "duplicate_metric_keys": 0, "sha256": csv_sha, "bytes": csv_len},
            }
        )
    )
    with pytest.raises(RuntimeError, match="nan_scores == 0"):
        v13_kernel.validate_and_publish_stage_b(v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True)
    assert not out_csv.exists()

    # 3. duplicate_metric_keys > 0 -> raises, out_csv NOT created
    rec_p.write_text(
        json.dumps(
            {
                "wall_s": 10.0,
                "devices": "0,1",
                "receipt": {"nan_scores": 0},
                "submission": {"rows": 1, "duplicate_metric_keys": 2, "sha256": csv_sha, "bytes": csv_len},
            }
        )
    )
    with pytest.raises(RuntimeError, match="duplicate_metric_keys == 0"):
        v13_kernel.validate_and_publish_stage_b(v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True)
    assert not out_csv.exists()

    # 4. Digest mismatch -> raises, out_csv NOT created
    rec_p.write_text(
        json.dumps(
            {
                "wall_s": 10.0,
                "devices": "0,1",
                "slot_fill_queries": 1,
                "receipt": {"nan_scores": 0, "queries": 1},
                "submission": {
                    "rows": 1,
                    "const_cco_rows": 0,
                    "duplicate_metric_keys": 0,
                    "sha256": "0" * 64,
                    "bytes": csv_len,
                },
            }
        )
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        v13_kernel.validate_and_publish_stage_b(v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True)
    assert not out_csv.exists()

    # 4b. Unaccounted CCO fallback row -> raises, out_csv NOT created
    rec_p.write_text(
        json.dumps(
            {
                "wall_s": 10.0,
                "devices": "0,1",
                "slot_fill_queries": 1,
                "receipt": {"nan_scores": 0, "queries": 1},
                "submission": {
                    "rows": 1,
                    "const_cco_rows": 1,
                    "duplicate_metric_keys": 0,
                    "sha256": csv_sha,
                    "bytes": csv_len,
                },
            }
        )
    )
    with pytest.raises(RuntimeError, match="const_cco_rows"):
        v13_kernel.validate_and_publish_stage_b(v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True)
    assert not out_csv.exists()

    # 4c. Incomplete Stage-B coverage (issued_queries < slot_fill_queries) -> raises
    rec_p.write_text(
        json.dumps(
            {
                "wall_s": 10.0,
                "devices": "0,1",
                "slot_fill_queries": 10,
                "receipt": {"nan_scores": 0, "queries": 8},
                "submission": {
                    "rows": 10,
                    "const_cco_rows": 2,
                    "duplicate_metric_keys": 0,
                    "sha256": csv_sha,
                    "bytes": csv_len,
                },
            }
        )
    )
    with pytest.raises(RuntimeError, match="incomplete Stage-B coverage"):
        v13_kernel.validate_and_publish_stage_b(v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True)
    assert not out_csv.exists()

    # 5. Valid receipt + exact digest -> atomically publishes out_csv!
    rec_p.write_text(
        json.dumps(
            {
                "wall_s": 10.0,
                "devices": "0,1",
                "slot_fill_queries": 1,
                "receipt": {"nan_scores": 0, "queries": 1},
                "submission": {
                    "rows": 1,
                    "const_cco_rows": 0,
                    "duplicate_metric_keys": 0,
                    "sha256": csv_sha,
                    "bytes": csv_len,
                },
            }
        )
    )
    rec = v13_kernel.validate_and_publish_stage_b(
        v8_work=v8_work, out=out_csv, ledger=ledger, rerun=True, expected_rows=1
    )
    assert out_csv.is_file()
    assert out_csv.read_bytes() == csv_bytes
    assert rec["receipt"]["nan_scores"] == 0


def test_fail_closed_stage_b_nonzero_exit_never_publishes_fsi_fix(
    tmp_path: Path, v13_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Stage-B subprocess exits non-zero on a real rerun, run_v8_release_stage raises and leaves WORK/submission.csv absent."""
    import subprocess

    in_root = tmp_path / "input"
    tree_root = tmp_path / "tree"
    work_root = tmp_path / "working"
    env = _build_synthetic_v13_input(in_root, v13_kernel=v13_kernel, monkeypatch=monkeypatch)

    monkeypatch.setattr(v13_kernel, "INPUT", in_root)
    monkeypatch.setattr(v13_kernel, "TREE", tree_root)
    monkeypatch.setattr(v13_kernel, "WORK", work_root)
    v13_kernel._FIND_CACHE.clear()

    out_csv = work_root / "submission.csv"
    ledger = tree_root / "ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    work_dir = tree_root / "writer/work"
    work_dir.mkdir(parents=True, exist_ok=True)

    class _FailProc:
        pid = 999999

        def wait(self, timeout=None):
            return 2

    with (
        mock.patch.object(subprocess, "Popen", return_value=_FailProc()),
        pytest.raises(subprocess.CalledProcessError) as exc_info,
    ):
            v13_kernel.run_v8_release_stage(
                writer=env["raw_writer"],
                work=work_dir,
                sample=env["raw_sample"],
                out=out_csv,
                workers=2,
                ledger=ledger,
                rerun=True,
            )
    assert exc_info.value.returncode == 2
    assert not out_csv.exists(), "FAIL-CLOSED violated: submission.csv must NOT exist when Stage-B exits non-zero"


def test_stub_deadline_sigalrm_raises_non_oserror_timeout(tmp_path: Path, v13_kernel) -> None:
    """_stub_deadline arms SIGALRM and raises CommitStubTimeout (NOT OSError), escaping discovery scandir catches."""
    import signal

    assert not issubclass(v13_kernel.CommitStubTimeout, OSError)
    assert not issubclass(v13_kernel.CommitStubTimeout, Exception)

    with mock.patch.object(signal, "alarm") as m_alarm:
        m_alarm.return_value = 0
        with v13_kernel._stub_deadline(60):
            handler = signal.getsignal(signal.SIGALRM)
            assert callable(handler)
            with pytest.raises(v13_kernel.CommitStubTimeout, match="60s quota-protection deadline"):
                handler(signal.SIGALRM, None)

            # Inject CommitStubTimeout inside os.scandir during discovery: MUST NOT be swallowed!
            def _alarm_scandir(_path):
                handler(signal.SIGALRM, None)

            v13_kernel._FIND_CACHE.clear()
            with (
                mock.patch.object(v13_kernel.os, "scandir", side_effect=_alarm_scandir),
                pytest.raises(v13_kernel.CommitStubTimeout),
            ):
                    v13_kernel._scan_input_markers(tmp_path)
        assert m_alarm.call_args_list[0].args == (60,)
        assert m_alarm.call_args_list[-1].args == (0,)


def test_count_universe_allows_wider_hits_past_32(tmp_path: Path) -> None:
    """ktrain.count_universe(allow_wider_hits=True) accepts window width > 32 and records exact widest & hits."""
    import numpy as np

    from casmi.e2s import ktrain

    cfg = ktrain.KConfig(count_hits=32)
    out = tmp_path / "edges.npz"
    keys = np.asarray([1, 2], dtype=np.int64)
    fake_edges = np.asarray([33, 5], dtype=np.int64)
    fake_costs = mock.MagicMock()
    fake_costs.inst = np.zeros((2, len(ktrain.INST_COSTS)), dtype=np.int64)

    with (
        mock.patch.object(ktrain.Costs, "of", return_value=fake_costs),
        mock.patch.object(ktrain.RaggedShape, "fit", return_value=mock.MagicMock()),
        mock.patch.object(ktrain, "pack_instances", return_value=np.asarray([2], dtype=np.int64)),
        mock.patch.object(ktrain, "CountShape", return_value=mock.MagicMock()),
        mock.patch.object(ktrain, "CountCollator", return_value=mock.MagicMock()),
        mock.patch.object(ktrain, "CountBatches", return_value=mock.MagicMock()),
        mock.patch.object(ktrain, "count_pass", return_value=(fake_edges, 33)),
    ):
        with pytest.raises(AssertionError, match="window of 33 rows"):
            ktrain.count_universe(mock.MagicMock(), mock.MagicMock(), keys, cfg, out, lambda *_: None)

        res = ktrain.count_universe(
            mock.MagicMock(), mock.MagicMock(), keys, cfg, out, lambda *_: None, allow_wider_hits=True
        )
    assert res["widest"] == 33
    saved = np.load(out)
    assert int(saved["widest"]) == 33
    assert int(saved["hits"]) == 33


def test_build_kaggle_release_commit_stub_and_transitive_import_guard(
    tmp_path: Path, builder_mod
) -> None:
    """build_kaggle_release.py writes canonical commit_stub pins and catches missing transitive imports."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "src/casmi").mkdir(parents=True)
    (fake_repo / "src/casmi/__init__.py").write_text("")
    for i in range(52):
        (fake_repo / f"src/casmi/m{i:02d}.py").write_text(f"X = {i}\n")
    (fake_repo / "scripts/v8_release").mkdir(parents=True)
    (fake_repo / "scripts/v8_release/run_v8_stage.py").write_text("import casmi.m00\n")
    (fake_repo / "scripts/v8_release/serve_v8_on_v7fix.py").write_text("from casmi.m01 import X\n")

    bundle = tmp_path / "bundle.json"
    bundle.write_text((REPO / "configs/v13_v8contract_cleanlib_bundle.json").read_text())
    sf = tmp_path / "slot_fill.json"
    sf.write_text('{"weights": {}}\n')
    ckpts = {}
    for k in ("fwd45", "fwd5", "fwd6", "e2e_v2", "tc_v3"):
        p = tmp_path / f"{k}.pt"
        p.write_bytes(f"ckpt-{k}".encode())
        ckpts[k] = p

    out_dir = tmp_path / "staged"
    summary = builder_mod.stage_dataset(
        repo_root=fake_repo,
        bundle_json=bundle,
        bundle_name="full5_22_18_12_8_40_v8arm2",
        slot_fill_weights=sf,
        fwd45_ckpt=ckpts["fwd45"],
        fwd5_ckpt=ckpts["fwd5"],
        fwd6_ckpt=ckpts["fwd6"],
        e2e_v2_ckpt=ckpts["e2e_v2"],
        tc_v3_ckpt=ckpts["tc_v3"],
        no_fwd40=True,
        fwd5_latent_ce=True,
        commit_stub=True,
        out_dir=out_dir,
        dataset_slug="marvintmb/casmi-v13-v8contract",
    )
    assert summary["missing_transitive_imports"] == 0
    assert summary["commit_stub_enabled"] is True
    assert summary["slot_fill_staged"] is True
    assert len(summary["checkpoints"]) == 5

    hdr = json.loads((out_dir / "casmi-v8-release.json").read_text())
    assert hdr["commit_stub"] == {
        "enabled": True,
        "test_sha256": builder_mod.VISIBLE_TEST_SHA256,
        "sample_sha256": builder_mod.VISIBLE_SAMPLE_SHA256,
    }
    assert hdr["no_fwd40"] is True
    assert hdr["fwd5_latent_ce"] is True
    assert hdr["slot_fill_weights_relpath"] == "slot_fill.json"

    # Missing transitive import MUST fail staging loudly
    (fake_repo / "scripts/v8_release/run_v8_stage.py").write_text("import casmi.nonexistent_module\n")
    with pytest.raises(RuntimeError, match="missing transitive imports"):
        builder_mod.stage_dataset(
            repo_root=fake_repo,
            bundle_json=bundle,
            fwd45_ckpt=ckpts["fwd45"],
            out_dir=tmp_path / "staged_bad",
        )
