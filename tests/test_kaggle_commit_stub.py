"""Unit tests for Kaggle Commit Stub + Preflight Mode (`--commit-stub`), Fail-Closed Quota Guards & Release Gate."""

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
    monkeypatch: pytest.MonkeyPatch | None = None,
    include_v7: bool = True,
    formula_head_enabled: bool = True,
    ortho_enabled: bool = False,
    ortho_uses_v7: bool = False,
    include_catalogue: bool = True,
    include_runtime: bool = True,
    pin_catalogue: bool = True,
    v10_header_overrides: dict | None = None,
    stage_script_text: str | None = None,
) -> dict[str, object]:
    """Create a complete synthetic `/kaggle/input`-like tree with pinned visible test & sample hashes."""
    comp = root / "competition"
    comp.mkdir(parents=True)
    raw_test = comp / "test.parquet"
    raw_test.write_bytes(b"PAR1-synthetic-visible-test-placeholder-bytes-v1")
    test_sha = _sha256_bytes(raw_test.read_bytes())
    test_sz = raw_test.stat().st_size

    raw_sample = comp / "sample_submission.csv"
    with raw_sample.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["molecule_id", "smiles"])
        w.writerow(["MOL_0001", "CCO;CCO;CCO"])
        w.writerow(["MOL_0002", "CCO;CCO;CCO"])
        w.writerow(["MOL_0003", "CCO;CCO;CCO"])
    sample_sha = _sha256_bytes(raw_sample.read_bytes())
    sample_sz = raw_sample.stat().st_size

    if monkeypatch is not None:
        monkeypatch.setattr(release_kernel, "VISIBLE_TEST_SHA256", test_sha)
        monkeypatch.setattr(release_kernel, "VISIBLE_TEST_BYTES", test_sz)
        monkeypatch.setattr(release_kernel, "VISIBLE_SAMPLE_SHA256", sample_sha)
        monkeypatch.setattr(release_kernel, "VISIBLE_SAMPLE_BYTES", sample_sz)

    raw_assets = root / "casmi-assets"
    (raw_assets / "wheels").mkdir(parents=True)
    (raw_assets / "data/db").mkdir(parents=True)
    (raw_assets / "casmi-assets.json").write_text(json.dumps({"format": "casmi-assets-v1"}))
    (raw_assets / "wheels/dummy-0.1-py3-none-any.whl").write_bytes(b"whl")
    db_bytes = b"synthetic-db-parquet"
    (raw_assets / "data/db/structures.parquet").write_bytes(db_bytes)
    db_sha = _sha256_bytes(db_bytes)
    _write_manifest(raw_assets)

    cat_pin: str | None = None
    if include_catalogue:
        raw_cat = root / "casmi-inverse-catalogue"
        raw_cat.mkdir()
        cat_raw = json.dumps({"catalogue_sha256": db_sha}).encode("utf-8")
        (raw_cat / "casmi-inverse-catalogue.json").write_bytes(cat_raw)
        cat_pin = _sha256_bytes(cat_raw)

    raw_overlay = root / "casmi-overlay"
    (raw_overlay / "src/casmi").mkdir(parents=True)
    (raw_overlay / "src/casmi/__init__.py").write_text("")
    ov_hdr: dict[str, object] = {"mode": "full"}
    if include_catalogue and pin_catalogue and cat_pin is not None:
        ov_hdr["inverse_catalogue_sha256"] = cat_pin
    (raw_overlay / "casmi-overlay.json").write_text(json.dumps(ov_hdr))

    raw_writer = root / "casmi-writer"
    (raw_writer / "src/casmi").mkdir(parents=True)
    (raw_writer / "src/casmi/__init__.py").write_text("")
    (raw_writer / "casmi-writer.json").write_text(json.dumps({"arguments": {}}))
    (raw_writer / "w1.py").write_text("print('ok')\n")
    (raw_writer / "weights.bin").write_bytes(b"writer-weights-payload")
    writer_manifest = _write_manifest(raw_writer)

    runtime_marker = None
    rt_manifest_count = 0
    if include_runtime:
        raw_rt = root / "casmi-torch-runtime"
        raw_rt.mkdir()
        (raw_rt / "site.tar.zst").write_bytes(b"torch-site-archive")
        runtime_marker = raw_rt / release_kernel.RUNTIME
        runtime_marker.write_text(json.dumps({"packages": {"torch": "2.6.0"}, "site": "site.tar.zst"}))
        rt_manifest_count = len(_write_manifest(raw_rt))

    raw_v10 = root / "casmi-v10-release"
    (raw_v10 / "src/casmi").mkdir(parents=True)
    (raw_v10 / "src/casmi/__init__.py").write_text("")
    (raw_v10 / "scripts/v10_release").mkdir(parents=True)
    real_stage_src = (
        stage_script_text
        if stage_script_text is not None
        else (REPO / "scripts/v10_release/run_v10_stage.py").read_text(encoding="utf-8")
    )
    (raw_v10 / "scripts/v10_release/run_v10_stage.py").write_text(real_stage_src, encoding="utf-8")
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

    return {
        "raw_test": raw_test,
        "raw_sample": raw_sample,
        "raw_assets": raw_assets,
        "raw_overlay": raw_overlay,
        "raw_writer": raw_writer,
        "raw_v10": raw_v10,
        "v10_header": v10_header,
        "v7_marker": v7_marker,
        "runtime_marker": runtime_marker,
        "test_sha": test_sha,
        "sample_sha": sample_sha,
        "v10_manifest_count": len(v10_manifest),
        "writer_manifest_count": len(writer_manifest),
        "runtime_manifest_count": rt_manifest_count,
    }


# ---------------------------------------------------------------------------
# 1. Fail-Closed Quota Protection & Rerun Safety Locks (P1-1, P2-1)
# ---------------------------------------------------------------------------


def test_commit_stub_rerun_lock_accepts_1_and_true_and_rejects_ambiguous(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel, monkeypatch=monkeypatch)
    # Kaggle sets KAGGLE_IS_COMPETITION_RERUN to '1' or 'true'/'True' on scoring reruns.
    for good_val in ("1", "true", "True", "TRUE", "yes"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", good_val)
        ok, digs = release_kernel.check_commit_stub_locks(
            env["v10_header"], env["raw_test"], env["raw_sample"], check=None, probe=None, token=None
        )
        assert ok is False and digs == {}
        assert "scoring rerun" in capsys.readouterr().out

    # Ambiguous values ('0', 'false', 'no', 'bogus') MUST FAIL FAST before any billed work
    for bad_val in ("0", "false", "False", "no", "bogus"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", bad_val)
        with pytest.raises(ValueError, match="ambiguous"):
            release_kernel.check_commit_stub_locks(
                env["v10_header"], env["raw_test"], env["raw_sample"], check=None, probe=None, token=None
            )


def test_commit_stub_fails_fast_on_sha_size_missing_or_conflict_never_burns_quota(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel, monkeypatch=monkeypatch)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)

    # 1. 1-byte SHA mutation on test.parquet -> FAILS FAST (never falls through to localize!)
    raw_test: Path = env["raw_test"]  # type: ignore[assignment]
    orig_t = raw_test.read_bytes()
    mut = bytearray(orig_t)
    mut[-1] ^= 0x01
    raw_test.write_bytes(bytes(mut))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        release_kernel.check_commit_stub_locks(
            env["v10_header"], raw_test, env["raw_sample"], check=None, probe=None, token=None
        )

    # 2. Wrong byte size (size check BEFORE hashing!) -> FAILS FAST
    raw_test.write_bytes(orig_t + b"extra")
    with pytest.raises(ValueError, match="byte size differs"):
        release_kernel.check_commit_stub_locks(
            env["v10_header"], raw_test, env["raw_sample"], check=None, probe=None, token=None
        )
    raw_test.write_bytes(orig_t)

    # 3. 1-byte mutation on sample_submission.csv -> FAILS FAST
    raw_sample: Path = env["raw_sample"]  # type: ignore[assignment]
    orig_s = raw_sample.read_bytes()
    mut_s = bytearray(orig_s)
    mut_s[-1] ^= 0x01
    raw_sample.write_bytes(bytes(mut_s))
    with pytest.raises(ValueError, match="SHA-256 differs"):
        release_kernel.check_commit_stub_locks(
            env["v10_header"], raw_test, raw_sample, check=None, probe=None, token=None
        )
    raw_sample.write_bytes(orig_s)

    # 4. check / probe / token conflicts -> FAIL FAST
    for kwargs in (
        {"check": Path("/tmp/ranked.json"), "probe": None, "token": None},
        {"check": None, "probe": "mask_c1", "token": None},
        {"check": None, "probe": None, "token": Path("/tmp/token.json")},
    ):
        with pytest.raises(ValueError, match="cannot combine commit_stub"):
            release_kernel.check_commit_stub_locks(env["v10_header"], raw_test, raw_sample, **kwargs)

    # 5. Missing v10 header when stub_required=True -> FAILS FAST
    with pytest.raises(FileNotFoundError, match="v10-release header is missing"):
        release_kernel.check_commit_stub_locks(
            None, raw_test, raw_sample, check=None, probe=None, token=None, stub_required=True
        )

    # 6. Explicitly disabled (None / enabled=False) without stub_required -> cleanly returns False
    for dis in (None, {"enabled": False, "test_sha256": env["test_sha"], "sample_sha256": env["sample_sha"]}):
        hdr = {**env["v10_header"], "commit_stub": dis}  # type: ignore[dict-item]
        ok, _ = release_kernel.check_commit_stub_locks(hdr, raw_test, raw_sample, check=None, probe=None, token=None)
        assert ok is False


def test_commit_stub_rejects_arbitrary_non_canonical_header_hashes(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Do NOT monkeypatch VISIBLE_* constants: synthetic files will NOT match canonical visible pins!
    env = _build_synthetic_kaggle_input(tmp_path / "input", release_kernel=release_kernel, monkeypatch=None)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    with pytest.raises(ValueError, match="canonical visible pins"):
        release_kernel.check_commit_stub_locks(
            env["v10_header"], env["raw_test"], env["raw_sample"], check=None, probe=None, token=None
        )


# ---------------------------------------------------------------------------
# 2. Full End-to-End Preflight Execution, Deduplicated CCO, & Defect Catching
# ---------------------------------------------------------------------------


def test_commit_stub_end_to_end_via_main_skips_localize_and_emits_deduped_cco(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_root = tmp_path / "input"
    work_root = tmp_path / "work"
    tree_root = tmp_path / "tree"
    env = _build_synthetic_kaggle_input(
        in_root, release_kernel=release_kernel, monkeypatch=monkeypatch, include_v7=True, formula_head_enabled=True
    )

    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(release_kernel, "INPUT", in_root)
    monkeypatch.setattr(release_kernel, "WORK", work_root)
    monkeypatch.setattr(release_kernel, "TREE", tree_root)
    release_kernel._FIND_CACHE.clear()

    fake_cuda = {
        "probe": "nvidia-smi",
        "available": True,
        "device_count": 2,
        "devices": [
            {"index": 0, "name": "Tesla T4", "vram_gib": 14.74},
            {"index": 1, "name": "Tesla T4", "vram_gib": 14.74},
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
    assert sub_out.is_file() and rec_out.is_file()
    # P2-2: Emits EXACTLY 1 `CCO` per ID (zero duplicate metric keys!)
    lines = sub_out.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "molecule_id,smiles",
        "MOL_0001,CCO",
        "MOL_0002,CCO",
        "MOL_0003,CCO",
    ]

    rec = json.loads(rec_out.read_text())
    assert rec["stub_active"] is True
    assert rec["test_sha256"] == env["test_sha"]
    assert rec["sample_sha256"] == env["sample_sha"]
    assert rec["submission_rows"] == 3
    assert rec["bundles_checked"]["runtime"] is True
    assert rec["bundles_checked"]["catalogue_pin_verified"] is True
    assert rec["bundles_checked"]["package-v7"] is True
    assert rec["v10_manifest_files"] == env["v10_manifest_count"]
    assert rec["writer_manifest_files"] == env["writer_manifest_count"]
    assert rec["runtime_manifest_files"] == env["runtime_manifest_count"]
    assert rec["py_compiled"] == 2
    assert rec["cuda"]["device_count"] == 2
    assert rec["elapsed_s"] >= 0


def test_commit_stub_preflight_catches_all_rerun_failure_defects(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    def _call(env_d, out_d):
        monkeypatch.setattr(release_kernel, "INPUT", env_d["raw_test"].parents[1])
        release_kernel._FIND_CACHE.clear()
        return release_kernel.run_commit_stub_preflight(
            raw_test=env_d["raw_test"],
            raw_sample=env_d["raw_sample"],
            raw_assets=env_d["raw_assets"],
            raw_overlay=env_d["raw_overlay"],
            raw_writer=env_d["raw_writer"],
            raw_v10=env_d["raw_v10"],
            v10_header=env_d["v10_header"],
            v7_marker=env_d["v7_marker"],
            runtime_marker=env_d["runtime_marker"],
            catalogue_attached=True,
            out_dir=out_d,
        )

    # 1. Truncated file in v10-release -> raises size_mismatch
    e1 = _build_synthetic_kaggle_input(tmp_path / "c1", release_kernel=release_kernel, monkeypatch=monkeypatch)
    (e1["raw_v10"] / "specuni/m0/ema_stage2b.pt").write_bytes(b"short")  # type: ignore[operator]
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(ValueError, match="size_mismatch"):
        _call(e1, tmp_path / "o1")

    # 2. Same-size tampered header (small-file SHA check!) -> raises sha_mismatch
    e2 = _build_synthetic_kaggle_input(tmp_path / "c2", release_kernel=release_kernel, monkeypatch=monkeypatch)
    p_hdr = e2["raw_v10"] / "casmi-v10-release.json"  # type: ignore[operator]
    raw_h = p_hdr.read_text()
    assert "test_commit_stub_arm" in raw_h
    p_hdr.write_text(raw_h.replace("test_commit_stub_arm", "test_commit_stub_MOD"))
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(ValueError, match="sha_mismatch"):
        _call(e2, tmp_path / "o2")

    # 3. Unlisted extra file in v10-release (exact membership!) -> raises unexpected
    e3 = _build_synthetic_kaggle_input(tmp_path / "c3", release_kernel=release_kernel, monkeypatch=monkeypatch)
    (e3["raw_v10"] / "stray_unlisted.txt").write_text("oops")  # type: ignore[operator]
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(ValueError, match="unexpected"):
        _call(e3, tmp_path / "o3")

    # 4. Missing runtime bundle -> raises FileNotFoundError
    e4 = _build_synthetic_kaggle_input(tmp_path / "c4", release_kernel=release_kernel, monkeypatch=monkeypatch, include_runtime=False)
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(FileNotFoundError, match="torch runtime"):
        _call(e4, tmp_path / "o4")

    # 5. Missing overlay/src tree -> raises FileNotFoundError
    e5 = _build_synthetic_kaggle_input(tmp_path / "c5", release_kernel=release_kernel, monkeypatch=monkeypatch)
    (e5["raw_overlay"] / "src/casmi/__init__.py").unlink()  # type: ignore[operator]
    (e5["raw_overlay"] / "src/casmi").rmdir()  # type: ignore[operator]
    (e5["raw_overlay"] / "src").rmdir()  # type: ignore[operator]
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(FileNotFoundError, match="overlay/src"):
        _call(e5, tmp_path / "o5")

    # 6. Catalogue pin mismatch -> raises ValueError
    e6 = _build_synthetic_kaggle_input(tmp_path / "c6", release_kernel=release_kernel, monkeypatch=monkeypatch)
    (tmp_path / "c6/casmi-inverse-catalogue/casmi-inverse-catalogue.json").write_text(json.dumps({"catalogue_sha256": "f" * 64}))
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(ValueError, match="catalogue manifest"):
        _call(e6, tmp_path / "o6")

    # 7. Missing sha256 metadata in package-v7 manifest -> raises ValueError
    e7 = _build_synthetic_kaggle_input(tmp_path / "c7", release_kernel=release_kernel, monkeypatch=monkeypatch)
    v7m = json.loads(e7["v7_marker"].read_text())  # type: ignore[union-attr]
    for entry in v7m["files"].values():
        entry.pop("sha256", None)
    e7["v7_marker"].write_text(json.dumps(v7m))  # type: ignore[union-attr]
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(ValueError, match="missing bytes/sha256"):
        _call(e7, tmp_path / "o7")

    # 8. Syntax error in run_v10_stage.py -> raises SyntaxError
    e8 = _build_synthetic_kaggle_input(tmp_path / "c8", release_kernel=release_kernel, monkeypatch=monkeypatch)
    (e8["raw_v10"] / "scripts/v10_release/run_v10_stage.py").write_text("def broken(:\n    pass\n")  # type: ignore[operator]
    _write_manifest(e8["raw_v10"])  # type: ignore[arg-type]
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(SyntaxError):
        _call(e8, tmp_path / "o8")

    # 9. Kaggle 2xT4 profile enforcement: 1x GPU fails when KAGGLE_KERNEL_RUN_TYPE is set
    e9 = _build_synthetic_kaggle_input(tmp_path / "c9", release_kernel=release_kernel, monkeypatch=monkeypatch)
    one_t4 = {"probe": "nvidia-smi", "available": True, "device_count": 1, "devices": [{"index": 0, "name": "Tesla T4", "vram_gib": 14.74}]}
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=one_t4), pytest.raises(RuntimeError, match="2xT4"):
        _call(e9, tmp_path / "o9")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    # 10. Unsupported CLI flag emitted by launcher vs older staged run_v10_stage.py -> FAIL-FAST!
    older_stage_src = (REPO / "scripts/v10_release/run_v10_stage.py").read_text(encoding="utf-8").replace(
        '"--member-rank-col"', '"--legacy-removed-member-rank-col"'
    )
    e10 = _build_synthetic_kaggle_input(
        tmp_path / "c10",
        release_kernel=release_kernel,
        monkeypatch=monkeypatch,
        v10_header_overrides={"member_rank_col": "s2"},
        stage_script_text=older_stage_src,
    )
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="unsupported CLI flag.*--member-rank-col"
    ):
        _call(e10, tmp_path / "o10")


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

    with pytest.raises(ValueError, match="commit_stub"):
        build_v10_mod.stage_v10_dataset(
            **base,
            out_dir=tmp_path / "out_conflict",
            commit_queries=32,
            commit_stub=True,
        )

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


def test_release_gate_commit_stub_enforces_canonical_visible_hashes(tmp_path: Path) -> None:
    from casmi.v10_native.release_gate import (
        VISIBLE_SAMPLE_SHA256,
        VISIBLE_TEST_SHA256,
        check_stage_receipt,
        check_staged_dataset,
        is_commit_stub_receipt,
    )

    def _make_ds(name: str, extra_hdr: dict) -> Path:
        ds = tmp_path / name
        ds.mkdir()
        hdr = {"zero_nist": True, "zero_pc_sids": True, "quarantine": False, **extra_hdr}
        (ds / "casmi-v10-release.json").write_text(json.dumps(hdr))
        _write_manifest(ds)
        return ds

    # Exact canonical visible pins -> PASS with warning
    ds_ok = _make_ds(
        "ds_ok",
        {"commit_stub": {"enabled": True, "test_sha256": VISIBLE_TEST_SHA256, "sample_sha256": VISIBLE_SAMPLE_SHA256}},
    )
    rep_ok = check_staged_dataset(ds_ok, verify_sha256=True, production_mode=True)
    assert rep_ok.passed, rep_ok.format_report()
    assert any(w.code == "COMMIT_STUB_ACTIVE" for w in rep_ok.warnings)

    # Arbitrary non-canonical 64-hex hashes -> HARD_FAIL HEADER_COMMIT_STUB_UNPINNED (P2-1!)
    ds_arb = _make_ds(
        "ds_arb",
        {"commit_stub": {"enabled": True, "test_sha256": "a" * 64, "sample_sha256": "b" * 64}},
    )
    rep_arb = check_staged_dataset(ds_arb, verify_sha256=True, production_mode=True)
    assert not rep_arb.passed
    assert any(f.code == "HEADER_COMMIT_STUB_UNPINNED" for f in rep_arb.hard_fails)

    # Conflict: both commit_stub.enabled=True and commit_queries set -> HARD_FAIL HEADER_COMMIT_MODE_CONFLICT
    ds_conflict = _make_ds(
        "ds_conflict",
        {
            "commit_stub": {"enabled": True, "test_sha256": VISIBLE_TEST_SHA256, "sample_sha256": VISIBLE_SAMPLE_SHA256},
            "commit_queries": {"molecules": 32, "stratified": True, "test_sha256": VISIBLE_TEST_SHA256},
        },
    )
    rep_conflict = check_staged_dataset(ds_conflict, verify_sha256=True, production_mode=True)
    assert not rep_conflict.passed
    assert any(f.code == "HEADER_COMMIT_MODE_CONFLICT" for f in rep_conflict.hard_fails)

    # Receipt confusion guard
    stub_rec = {"format": "casmi-commit-stub-receipt-v1", "stub_active": True}
    assert is_commit_stub_receipt(stub_rec) is True
    rep_rec = check_stage_receipt(stub_rec, production_mode=True)
    assert not rep_rec.passed
    assert any(f.code == "COMMIT_STUB_RECEIPT_NOT_FULL_STAGE" for f in rep_rec.hard_fails)


def test_default_commit_stub_only_guard_fails_closed_when_v10_missing(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-3: Launcher defaults DEFAULT_COMMIT_STUB_ONLY=True so even a missing v10 dataset attachment
    on a billed commit fails fast instead of falling through into the 2h full pipeline."""
    monkeypatch.delenv(release_kernel.RERUN, raising=False)
    monkeypatch.delenv(release_kernel.COMMIT_STUB_REQUIRED_ENV, raising=False)
    assert release_kernel.DEFAULT_COMMIT_STUB_ONLY is True
    assert release_kernel._parse_commit_stub_required_flag() is True

    raw_test = tmp_path / "test.parquet"
    raw_sample = tmp_path / "sample_submission.csv"
    raw_test.write_bytes(b"x")
    raw_sample.write_bytes(b"y")
    with pytest.raises(FileNotFoundError, match="v10-release header is missing"):
        release_kernel.check_commit_stub_locks(
            None,
            raw_test,
            raw_sample,
            check=None,
            probe=None,
            token=None,
            stub_required=release_kernel._parse_commit_stub_required_flag(),
        )

    # Scoring rerun (KAGGLE_IS_COMPETITION_RERUN=1) ALWAYS bypasses stub guard cleanly
    monkeypatch.setenv(release_kernel.RERUN, "1")
    active, _ = release_kernel.check_commit_stub_locks(
        None,
        raw_test,
        raw_sample,
        check=None,
        probe=None,
        token=None,
        stub_required=release_kernel._parse_commit_stub_required_flag(),
    )
    assert active is False


def test_commit_stub_slot_fill_resolver_and_real_argparse_validation(
    tmp_path: Path, release_kernel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 hardening: shared slot_fill.json resolver + real argparse parse-only validation in commit_stub."""
    import time

    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    cpu_cuda = {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": []}

    def _call(env_d, out_d):
        monkeypatch.setattr(release_kernel, "INPUT", env_d["raw_test"].parents[1])
        release_kernel._FIND_CACHE.clear()
        return release_kernel.run_commit_stub_preflight(
            raw_test=env_d["raw_test"],
            raw_sample=env_d["raw_sample"],
            raw_assets=env_d["raw_assets"],
            raw_overlay=env_d["raw_overlay"],
            raw_writer=env_d["raw_writer"],
            raw_v10=env_d["raw_v10"],
            v10_header=env_d["v10_header"],
            v7_marker=env_d["v7_marker"],
            runtime_marker=env_d["runtime_marker"],
            catalogue_attached=True,
            out_dir=out_d,
        )

    # (a) Missing slot_fill.json when v11_unify_bundle_relpath is set MUST fail --commit-stub loudly!
    e_miss_sf = _build_synthetic_kaggle_input(
        tmp_path / "miss_sf",
        release_kernel=release_kernel,
        monkeypatch=monkeypatch,
        v10_header_overrides={"v11_unify_bundle_relpath": "unify/bundle.json"},
    )
    (e_miss_sf["raw_v10"] / "unify").mkdir(parents=True, exist_ok=True)  # type: ignore[operator]
    (e_miss_sf["raw_v10"] / "unify/bundle.json").write_text('{"format": "common_key_v1"}\n')  # type: ignore[operator]
    _write_manifest(e_miss_sf["raw_v10"])  # type: ignore[arg-type]
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        FileNotFoundError, match="v11-Unify requires slot_fill\\.json"
    ):
        _call(e_miss_sf, tmp_path / "out_miss_sf")

    # Adding slot_fill.json in raw_writer (fallback location used on rerun) passes cleanly in < 1s!
    (e_miss_sf["raw_writer"] / "slot_fill.json").write_text('{"weights": {}}\n')  # type: ignore[operator]
    _write_manifest(e_miss_sf["raw_writer"])  # type: ignore[arg-type]
    t0 = time.monotonic()
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda):
        rec_ok = _call(e_miss_sf, tmp_path / "out_ok_sf")
    elapsed = time.monotonic() - t0
    assert rec_ok is not None and rec_ok["stub_active"] is True
    assert elapsed < 1.0, f"Valid commit_stub preflight took {elapsed:.2f}s (expected < 1s)"

    # (b) Invalid flag VALUE (`--member-rank-col unknown`) MUST fail --commit-stub loudly via real argparse!
    e_bad_val = _build_synthetic_kaggle_input(
        tmp_path / "bad_val",
        release_kernel=release_kernel,
        monkeypatch=monkeypatch,
        v10_header_overrides={"member_rank_col": "unknown"},
    )
    with mock.patch.object(release_kernel, "_probe_cuda_preflight", return_value=cpu_cuda), pytest.raises(
        ValueError, match="argparse rejected.*invalid choice.*unknown"
    ):
        _call(e_bad_val, tmp_path / "out_bad_val")

    # (b2) Invalid numeric type (`--top-k` non-int) also rejected cleanly by _verify_stage_cli_compat
    real_src = (REPO / "scripts/v10_release/run_v10_stage.py").read_text(encoding="utf-8")
    bad_type_cmd = [
        sys.executable,
        "scripts/v10_release/run_v10_stage.py",
        "--writer-work", "/tmp/w",
        "--test-dir", "/tmp/t",
        "--library-gnps", "/tmp/l",
        "--specuni-ckpt", "/tmp/s.pt",
        "--c1-ckpt", "/tmp/c1.pt",
        "--sample", "/tmp/sample.csv",
        "--work", "/tmp/work",
        "--top-k", "not_an_int",
    ]
    with pytest.raises(ValueError, match="argparse rejected.*invalid int value"):
        release_kernel._verify_stage_cli_compat(bad_type_cmd, real_src)

    # (d) Quota/rerun/deadline invariants remain 100% intact
    assert release_kernel.DEFAULT_COMMIT_STUB_ONLY is True
    assert release_kernel.COMMIT_STUB_DEADLINE_S == 60
    for val in ("1", "true", "yes"):
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", val)
        assert release_kernel._parse_rerun_flag() is True
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    assert release_kernel._parse_rerun_flag() is False

