"""Unit tests for Kaggle Commit Stub + Preflight Mode (`--commit-stub`), Triple-Lock Gate, Builder & Release Gate."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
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
def release_kernel():
    return _load_module("casmi_arm_v10_release_stub_mod", REPO / "kaggle/v10_release/casmi_arm_v10_release.py")


@pytest.fixture(scope="module")
def build_v10_mod():
    return _load_module("build_kaggle_v10_stub_mod", REPO / "scripts/v10_release/build_kaggle_v10.py")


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


def _build_synthetic_kaggle_input(
    root: Path,
    *,
    release_kernel,
    include_v7: bool = True,
    formula_head_enabled: bool = True,
    ortho_enabled: bool = False,
    ortho_uses_v7: bool = False,
    include_catalogue: bool = True,
    v10_header_overrides: dict | None = None,
) -> dict[str, object]:
    """Create a complete synthetic `/kaggle/input`-like tree with pinned visible test & sample hashes."""
    comp = root / "competition"
    comp.mkdir(parents=True)
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"PAR1-synthetic-visible-test-placeholder-bytes-v1")
    test_sha = _sha256_bytes(raw_test.read_bytes())

    raw_sample = comp / "sample_submission.csv"
    with raw_sample.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["MOL_0001", "CCO"])
        w.writerow(["MOL_0002", "CCC"])
        w.writerow(["MOL_0003", "c1ccccc1"])
    sample_sha = _sha256_bytes(raw_sample.read_bytes())

    raw_assets = root / "casmi-assets"
    raw_assets.mkdir()
    (raw_assets / "casmi-assets.json").write_text(json.dumps({"format": "casmi-assets-v1"}))

    raw_overlay = root / "casmi-overlay"
    raw_overlay.mkdir()
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps({"mode": "full"}))

    raw_writer = root / "casmi-writer"
    raw_writer.mkdir()
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
    (raw_writer / "w1.py").write_text("print('ok')\n")
    (raw_writer / "weights.bin").write_bytes(b"writer-weights-payload")
    writer_manifest = _write_manifest(raw_writer)

    raw_v10 = root / "casmi-v10-release"
    (raw_v10 / "scripts/v10_release").mkdir(parents=True)
    (raw_v10 / "scripts/v10_release/run_v10_stage.py").write_text("def main():\n    return 0\n")
    (raw_v10 / "stage_a_fast/overlay/src/casmi").mkdir(parents=True)
    (raw_v10 / "stage_a_fast/overlay/src/casmi/cache.py").write_text("CACHE_READY = True\n")
    (raw_v10 / "specuni/m0").mkdir(parents=True)
    (raw_v10 / "specuni/m0/ema_stage2b.pt").write_bytes(b"specuni-ckpt")
    (raw_v10 / "c1_matcher/pf").mkdir(parents=True)
    (raw_v10 / "c1_matcher/pf/best.pt").write_bytes(b"c1-ckpt")
    (raw_v10 / "library_open_v2").mkdir(parents=True)
    (raw_v10 / "library_open_v2/structures.parquet").write_bytes(b"lib-structs")

    v10_header: dict[str, object] = {
        "format": "casmi-v10-release-v1",
        "arm_name": "test_commit_stub_arm",
        "zero_nist": True,
        "zero_pc_sids": True,
        "quarantine": False,
        "specuni_relpaths": ["specuni/m0/ema_stage2b.pt"],
        "c1_relpath": "c1_matcher/pf/best.pt",
        "library_gnps_relpath": "library_open_v2",
        "commit_queries": None,
        "commit_stub": {
            "enabled": True,
            "test_sha256": test_sha,
            "sample_sha256": sample_sha,
        },
        "orthogonal_physics": {"enabled": ortho_enabled, "uses_package_v7": ortho_uses_v7},
        "formula_head": {"enabled": formula_head_enabled},
    }
    if v10_header_overrides:
        v10_header.update(v10_header_overrides)
    (raw_v10 / "casmi-v10-release.json").write_text(json.dumps(v10_header, indent=2, sort_keys=True) + "\n")
    v10_manifest = _write_manifest(raw_v10)

    v7_marker = None
    if include_v7:
        raw_v7 = root / "casmi-package-v7"
        raw_v7.mkdir()
        v7_files: dict[str, dict[str, object]] = {}
        needed = (
            (release_kernel.V7_ORTHO_NEEDED if ortho_enabled and ortho_uses_v7 else ())
            + (release_kernel.V7_FORMULA_HEAD_NEEDED if formula_head_enabled else ())
        )
        for rel in needed:
            p = raw_v7 / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = f"v7-payload-{rel}".encode()
            p.write_bytes(payload)
            v7_files[rel] = {"bytes": len(payload), "sha256": _sha256_bytes(payload)}
        v7_marker = raw_v7 / "casmi-c3-v7.json"
        v7_marker.write_text(json.dumps({"format": "casmi-c3-v7", "files": v7_files}))

    if include_catalogue:
        raw_cat = root / "casmi-inverse-catalogue"
        raw_cat.mkdir()
        (raw_cat / "casmi-inverse-catalogue.json").write_text(json.dumps({"catalogue_sha256": "a" * 64}))

    return {
        "raw_test": raw_test,
        "raw_sample": raw_sample,
        "raw_assets": raw_assets,
        "raw_overlay": raw_overlay,
        "raw_writer": raw_writer,
        "raw_v10": raw_v10,
        "v10_header": v10_header,
        "v7_marker": v7_marker,
        "test_sha": test_sha,
        "sample_sha": sample_sha,
        "v10_manifest_count": len(v10_manifest),
        "writer_manifest_count": len(writer_manifest),
    }


# ---------------------------------------------------------------------------
# 1. Triple-Lock Safety Gate Tests (Locks 1-4)
# ---------------------------------------------------------------------------


def test_commit_stub_rerun_lock_blocks_even_when_hashes_match(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel)
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    ok, digs = release_kernel.check_commit_stub_locks(
        env["v10_header"], env["raw_test"], env["raw_sample"], check=None, probe=None, token=None
    )
    assert ok is False
    assert digs == {}
    assert "KAGGLE_IS_COMPETITION_RERUN" in capsys.readouterr().out

    res = release_kernel.run_commit_stub_preflight(
        raw_test=env["raw_test"],
        raw_sample=env["raw_sample"],
        raw_assets=env["raw_assets"],
        raw_overlay=env["raw_overlay"],
        raw_writer=env["raw_writer"],
        raw_v10=env["raw_v10"],
        v10_header=env["v10_header"],
        v7_marker=env["v7_marker"],
        catalogue_attached=True,
        out_dir=tmp_path / "out",
    )
    assert res is None
    assert not (tmp_path / "out/submission.csv").exists()


def test_commit_stub_test_sha256_lock_1byte_mutation(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    raw_test: Path = env["raw_test"]  # type: ignore[assignment]
    orig = bytearray(raw_test.read_bytes())
    orig[-1] ^= 0x01
    raw_test.write_bytes(bytes(orig))

    ok, digs = release_kernel.check_commit_stub_locks(
        env["v10_header"], raw_test, env["raw_sample"], check=None, probe=None, token=None
    )
    assert ok is False
    assert digs == {}
    assert "SHA-256 differs" in capsys.readouterr().out


def test_commit_stub_sample_sha256_lock_1byte_mutation(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    raw_sample: Path = env["raw_sample"]  # type: ignore[assignment]
    orig = bytearray(raw_sample.read_bytes())
    orig[-1] ^= 0x01
    raw_sample.write_bytes(bytes(orig))

    ok, digs = release_kernel.check_commit_stub_locks(
        env["v10_header"], env["raw_test"], raw_sample, check=None, probe=None, token=None
    )
    assert ok is False
    assert digs == {}
    assert "SHA-256 differs" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs",
    [
        {"check": Path("/tmp/ranked.json"), "probe": None, "token": None},
        {"check": None, "probe": "mask_c1", "token": None},
        {"check": None, "probe": None, "token": Path("/tmp/token.json")},
    ],
)
def test_commit_stub_non_normal_mode_lock(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch, kwargs: dict
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    ok, digs = release_kernel.check_commit_stub_locks(
        env["v10_header"], env["raw_test"], env["raw_sample"], **kwargs
    )
    assert ok is False
    assert digs == {}


@pytest.mark.parametrize(
    "bad_spec",
    [
        None,
        {"enabled": False, "test_sha256": "a" * 64, "sample_sha256": "b" * 64},
        {"enabled": True, "test_sha256": "short", "sample_sha256": "b" * 64},
        {"enabled": True, "test_sha256": "a" * 64, "sample_sha256": "not-hex-" + "0" * 56},
        {"enabled": "yes", "test_sha256": "a" * 64, "sample_sha256": "b" * 64},
        "invalid",
    ],
)
def test_commit_stub_header_lock_rejects_unpinned_or_disabled(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch, bad_spec
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    hdr = {**env["v10_header"], "commit_stub": bad_spec}  # type: ignore[dict-item]
    ok, _ = release_kernel.check_commit_stub_locks(
        hdr, env["raw_test"], env["raw_sample"], check=None, probe=None, token=None
    )
    assert ok is False


# ---------------------------------------------------------------------------
# 2. Full End-to-End Preflight Stub Execution & Defect Catching
# ---------------------------------------------------------------------------


def test_commit_stub_end_to_end_via_main_skips_localize(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_root = tmp_path / "input"
    work_root = tmp_path / "work"
    tree_root = tmp_path / "tree"
    env = _build_synthetic_kaggle_input(in_root, release_kernel=release_kernel, include_v7=True, formula_head_enabled=True)

    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(release_kernel, "INPUT", in_root)
    monkeypatch.setattr(release_kernel, "WORK", work_root)
    monkeypatch.setattr(release_kernel, "TREE", tree_root)
    release_kernel._FIND_CACHE.clear()

    fake_cuda = {
        "torch_importable": True,
        "torch_version": "2.6.0",
        "available": True,
        "device_count": 2,
        "devices": [
            {"index": 0, "name": "Tesla T4", "vram_gib": 14.74, "capability": [7, 5]},
            {"index": 1, "name": "Tesla T4", "vram_gib": 14.74, "capability": [7, 5]},
        ],
    }

    with (
        mock.patch.object(release_kernel, "localize", side_effect=AssertionError("localize() MUST NOT be called")) as m_loc,
        mock.patch.object(release_kernel, "install_runtime", side_effect=AssertionError("install_runtime() MUST NOT be called")),
        mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=fake_cuda),
    ):
        release_kernel.main()

    assert m_loc.call_count == 0
    sub_out = work_root / "submission.csv"
    rec_out = work_root / "commit_stub_receipt.json"
    assert sub_out.is_file()
    assert rec_out.is_file()
    assert sub_out.read_bytes() == env["raw_sample"].read_bytes()  # type: ignore[union-attr]

    rec = json.loads(rec_out.read_text())
    assert rec["stub_active"] is True
    assert rec["test_sha256"] == env["test_sha"]
    assert rec["sample_sha256"] == env["sample_sha"]
    assert rec["submission_rows"] == 3
    assert rec["bundles_checked"]["assets"] is True
    assert rec["bundles_checked"]["overlay"] is True
    assert rec["bundles_checked"]["writer"] is True
    assert rec["bundles_checked"]["v10-release"] is True
    assert rec["bundles_checked"]["package-v7"] is True
    assert rec["bundles_checked"]["catalogue"] is True
    assert rec["v10_manifest_files"] == env["v10_manifest_count"]
    assert rec["writer_manifest_files"] == env["writer_manifest_count"]
    assert rec["py_compiled"] == 2  # run_v10_stage.py + stage_a_fast/overlay/src/casmi/cache.py
    assert rec["cuda"]["device_count"] == 2
    assert rec["free_disk_gb"] > 0
    assert rec["elapsed_s"] >= 0


def test_commit_stub_preflight_catches_truncated_missing_and_syntax_defects(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    cpu_cuda = {"torch_importable": True, "torch_version": "2.6.0", "available": False, "device_count": 0, "devices": []}

    # 1. Truncated file in v10-release casmi-release.json -> raises ValueError
    e1 = _build_synthetic_kaggle_input(tmp_path / "case_trunc", release_kernel=release_kernel)
    (e1["raw_v10"] / "specuni/m0/ema_stage2b.pt").write_bytes(b"short")  # type: ignore[operator]
    with (
        mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda),
        pytest.raises(ValueError, match="size_mismatch"),
    ):
        release_kernel.run_commit_stub_preflight(
            raw_test=e1["raw_test"],
            raw_sample=e1["raw_sample"],
            raw_assets=e1["raw_assets"],
            raw_overlay=e1["raw_overlay"],
            raw_writer=e1["raw_writer"],
            raw_v10=e1["raw_v10"],
            v10_header=e1["v10_header"],
            v7_marker=e1["v7_marker"],
            catalogue_attached=True,
            out_dir=tmp_path / "out1",
        )

    # 2. Missing file in writer casmi-release.json -> raises ValueError
    e2 = _build_synthetic_kaggle_input(tmp_path / "case_missing", release_kernel=release_kernel)
    (e2["raw_writer"] / "weights.bin").unlink()  # type: ignore[operator]
    with (
        mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda),
        pytest.raises(ValueError, match="missing"),
    ):
        release_kernel.run_commit_stub_preflight(
            raw_test=e2["raw_test"],
            raw_sample=e2["raw_sample"],
            raw_assets=e2["raw_assets"],
            raw_overlay=e2["raw_overlay"],
            raw_writer=e2["raw_writer"],
            raw_v10=e2["raw_v10"],
            v10_header=e2["v10_header"],
            v7_marker=e2["v7_marker"],
            catalogue_attached=True,
            out_dir=tmp_path / "out2",
        )

    # 3. Syntax error in run_v10_stage.py (even with matching manifest size!) -> raises SyntaxError
    e3 = _build_synthetic_kaggle_input(tmp_path / "case_syntax", release_kernel=release_kernel)
    (e3["raw_v10"] / "scripts/v10_release/run_v10_stage.py").write_text("def broken(:\n    pass\n")  # type: ignore[operator]
    _write_manifest(e3["raw_v10"])  # type: ignore[arg-type]
    with (
        mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda),
        pytest.raises(SyntaxError),
    ):
        release_kernel.run_commit_stub_preflight(
            raw_test=e3["raw_test"],
            raw_sample=e3["raw_sample"],
            raw_assets=e3["raw_assets"],
            raw_overlay=e3["raw_overlay"],
            raw_writer=e3["raw_writer"],
            raw_v10=e3["raw_v10"],
            v10_header=e3["v10_header"],
            v7_marker=e3["v7_marker"],
            catalogue_attached=True,
            out_dir=tmp_path / "out3",
        )

    # 4. Missing package-v7 when formula_head.enabled=True -> raises FileNotFoundError
    e4 = _build_synthetic_kaggle_input(tmp_path / "case_nov7", release_kernel=release_kernel, include_v7=False, formula_head_enabled=True)
    with (
        mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda),
        pytest.raises(FileNotFoundError, match="package-v7"),
    ):
        release_kernel.run_commit_stub_preflight(
            raw_test=e4["raw_test"],
            raw_sample=e4["raw_sample"],
            raw_assets=e4["raw_assets"],
            raw_overlay=e4["raw_overlay"],
            raw_writer=e4["raw_writer"],
            raw_v10=e4["raw_v10"],
            v10_header=e4["v10_header"],
            v7_marker=None,
            catalogue_attached=False,
            out_dir=tmp_path / "out4",
        )

    # 5. CPU-only succeeds locally when KAGGLE_KERNEL_RUN_TYPE is unset, but fails when set!
    e5 = _build_synthetic_kaggle_input(tmp_path / "case_cuda", release_kernel=release_kernel)
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda):
        rec_cpu = release_kernel.run_commit_stub_preflight(
            raw_test=e5["raw_test"],
            raw_sample=e5["raw_sample"],
            raw_assets=e5["raw_assets"],
            raw_overlay=e5["raw_overlay"],
            raw_writer=e5["raw_writer"],
            raw_v10=e5["raw_v10"],
            v10_header=e5["v10_header"],
            v7_marker=e5["v7_marker"],
            catalogue_attached=True,
            out_dir=tmp_path / "out5_cpu",
        )
        assert rec_cpu is not None and rec_cpu["cuda"]["device_count"] == 0

        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
        with pytest.raises(RuntimeError, match="KAGGLE_KERNEL_RUN_TYPE"):
            release_kernel.run_commit_stub_preflight(
                raw_test=e5["raw_test"],
                raw_sample=e5["raw_sample"],
                raw_assets=e5["raw_assets"],
                raw_overlay=e5["raw_overlay"],
                raw_writer=e5["raw_writer"],
                raw_v10=e5["raw_v10"],
                v10_header=e5["v10_header"],
                v7_marker=e5["v7_marker"],
                catalogue_attached=True,
                out_dir=tmp_path / "out5_kaggle",
            )


# ---------------------------------------------------------------------------
# 3. Builder (`build_kaggle_v10.py`) & Release Gate (`release_gate.py`) Tests
# ---------------------------------------------------------------------------


def _make_minimal_stage_inputs(tmp_path: Path, build_v10_mod) -> dict[str, object]:
    import polars as pl

    tmp_path.mkdir(parents=True, exist_ok=True)
    fake_repo = tmp_path / "repo"
    (fake_repo / "src/casmi").mkdir(parents=True)
    (fake_repo / "src/casmi/__init__.py").write_text("__version__ = '0.0.0'\n")
    for idx in range(52):
        (fake_repo / f"src/casmi/m{idx:02d}.py").write_text(f"VAL = {idx}\n")
    (fake_repo / "scripts/v10_release").mkdir(parents=True)
    (fake_repo / "scripts/v10_release/run_v10_stage.py").write_text("import casmi\n")

    su_ckpt = tmp_path / "specuni_m0.pt"
    su_ckpt.write_bytes(b"specuni")
    c1_ckpt = tmp_path / "c1" / "best.pt"
    c1_ckpt.parent.mkdir(parents=True)
    c1_ckpt.write_bytes(b"c1")
    lib_dir = tmp_path / "library_open_v2"
    (lib_dir / "spectra_store").mkdir(parents=True)
    tiny_pq = pl.DataFrame({"ik14": ["AAAAAAAAAAAAAA"], "smiles": ["CCO"]})
    tiny_pq.write_parquet(lib_dir / "structures.parquet")
    for fn in build_v10_mod.LIBRARY_STORE_FILES:
        if fn.endswith(".parquet"):
            tiny_pq.write_parquet(lib_dir / "spectra_store" / fn)
        else:
            (lib_dir / "spectra_store" / fn).write_bytes(b"x")
    return {
        "repo_root": fake_repo,
        "arm_name": "unit_stub_test",
        "specuni_ckpts": [("m0", su_ckpt)],
        "c1_ckpt": c1_ckpt,
        "library_gnps_dir": lib_dir,
    }


def test_build_kaggle_v10_commit_stub_and_conflict(tmp_path: Path, build_v10_mod) -> None:
    from casmi.v10_native.release_gate import check_staged_dataset

    assert build_v10_mod.VISIBLE_TEST_SHA256 == "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
    assert build_v10_mod.VISIBLE_SAMPLE_SHA256 == "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"

    base = _make_minimal_stage_inputs(tmp_path / "inputs", build_v10_mod)

    # Conflict: commit_stub=True + commit_queries=32 MUST raise ValueError immediately
    with pytest.raises(ValueError, match="commit_stub"):
        build_v10_mod.stage_v10_dataset(
            **base,
            out_dir=tmp_path / "out_conflict",
            commit_queries=32,
            commit_stub=True,
        )

    # Staging with commit_stub=True emits pinned test_sha256 & sample_sha256 and passes check_staged_dataset with warning
    out_stub = tmp_path / "out_stub"
    build_v10_mod.stage_v10_dataset(**base, out_dir=out_stub, commit_stub=True)
    hdr = json.loads((out_stub / "casmi-v10-release.json").read_text())
    assert hdr["commit_queries"] is None
    assert hdr["commit_stub"] == {
        "enabled": True,
        "test_sha256": build_v10_mod.VISIBLE_TEST_SHA256,
        "sample_sha256": build_v10_mod.VISIBLE_SAMPLE_SHA256,
    }

    rep = check_staged_dataset(out_stub, verify_sha256=True, production_mode=True)
    assert rep.passed, rep.format_report()
    assert any(w.code == "COMMIT_STUB_ACTIVE" for w in rep.warnings)

    # Default commit_stub=False emits commit_stub=None
    out_default = tmp_path / "out_default"
    build_v10_mod.stage_v10_dataset(**base, out_dir=out_default, commit_stub=False)
    hdr_def = json.loads((out_default / "casmi-v10-release.json").read_text())
    assert hdr_def["commit_stub"] is None

    # CLI conflict check: --commit-stub + --commit-queries 32 raises ValueError
    argv_conflict = [
        "build_kaggle_v10.py",
        "--repo-root", str(base["repo_root"]),
        "--arm-name", "cli_conflict",
        "--specuni-ckpt", f"m0={base['specuni_ckpts'][0][1]}",
        "--c1-ckpt", str(base["c1_ckpt"]),
        "--library-gnps", str(base["library_gnps_dir"]),
        "--out", str(tmp_path / "out_cli_conflict"),
        "--commit-stub",
        "--commit-queries", "32",
    ]
    with (
        mock.patch.object(sys, "argv", argv_conflict),
        pytest.raises(ValueError, match="--commit-stub"),
    ):
        build_v10_mod.main()


def test_release_gate_commit_stub_validation_and_receipt_guard(tmp_path: Path) -> None:
    from casmi.v10_native.release_gate import (
        check_stage_receipt,
        check_staged_dataset,
        is_commit_stub_receipt,
    )

    def _make_ds(name: str, extra_hdr: dict) -> Path:
        ds = tmp_path / name
        ds.mkdir()
        hdr = {
            "zero_nist": True,
            "zero_pc_sids": True,
            "quarantine": False,
            **extra_hdr,
        }
        (ds / "casmi-v10-release.json").write_text(json.dumps(hdr))
        _write_manifest(ds)
        return ds

    # Valid pinned commit_stub -> PASS with COMMIT_STUB_ACTIVE warning
    ds_ok = _make_ds(
        "ds_ok",
        {"commit_stub": {"enabled": True, "test_sha256": "a" * 64, "sample_sha256": "b" * 64}},
    )
    rep_ok = check_staged_dataset(ds_ok, verify_sha256=True, production_mode=True)
    assert rep_ok.passed, rep_ok.format_report()
    assert any(w.code == "COMMIT_STUB_ACTIVE" for w in rep_ok.warnings)

    # Unpinned sample_sha256 -> HARD_FAIL HEADER_COMMIT_STUB_UNPINNED
    ds_unpinned = _make_ds(
        "ds_unpinned",
        {"commit_stub": {"enabled": True, "test_sha256": "a" * 64, "sample_sha256": "short"}},
    )
    rep_unpinned = check_staged_dataset(ds_unpinned, verify_sha256=True, production_mode=True)
    assert not rep_unpinned.passed
    assert any(f.code == "HEADER_COMMIT_STUB_UNPINNED" for f in rep_unpinned.hard_fails)

    # Non-mapping commit_stub -> HARD_FAIL HEADER_COMMIT_STUB_UNPINNED
    ds_nonmap = _make_ds("ds_nonmap", {"commit_stub": True})
    rep_nonmap = check_staged_dataset(ds_nonmap, verify_sha256=True, production_mode=True)
    assert not rep_nonmap.passed
    assert any(f.code == "HEADER_COMMIT_STUB_UNPINNED" for f in rep_nonmap.hard_fails)

    # Conflict: both commit_stub.enabled=True and commit_queries set -> HARD_FAIL HEADER_COMMIT_MODE_CONFLICT
    ds_conflict = _make_ds(
        "ds_conflict",
        {
            "commit_stub": {"enabled": True, "test_sha256": "a" * 64, "sample_sha256": "b" * 64},
            "commit_queries": {"molecules": 32, "stratified": True, "test_sha256": "a" * 64},
        },
    )
    rep_conflict = check_staged_dataset(ds_conflict, verify_sha256=True, production_mode=True)
    assert not rep_conflict.passed
    assert any(f.code == "HEADER_COMMIT_MODE_CONFLICT" for f in rep_conflict.hard_fails)

    # Receipt confusion guard: commit_stub_receipt.json MUST NOT silently pass check_stage_receipt
    stub_rec = {"format": "casmi-commit-stub-receipt-v1", "stub_active": True}
    assert is_commit_stub_receipt(stub_rec) is True
    assert is_commit_stub_receipt({"write_stats": {"total_rows": 400, "v10_rows": 400}}) is False
    rep_rec = check_stage_receipt(stub_rec, production_mode=True)
    assert not rep_rec.passed
    assert any(f.code == "COMMIT_STUB_RECEIPT_NOT_FULL_STAGE" for f in rep_rec.hard_fails)
