"""Exercise release admission using tiny payloads, without installing or running models."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def kernel():
    path = Path(__file__).resolve().parents[1] / "kaggle/kernel/casmi_submit.py"
    spec = importlib.util.spec_from_file_location("casmi_submit_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_release(root, marker="casmi-assets.json"):
    root.mkdir(parents=True)
    payload = {marker: b"{}", "src/casmi/__init__.py": b"# payload\n", "wheels/example.whl": b"wheel"}
    for name, content in payload.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {
        "format": "casmi.release.v1",
        "files": {name: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
                  for name, content in payload.items()},
    }
    (root / "casmi-release.json").write_text(json.dumps(manifest))
    return manifest


def test_verify_release_includes_markers_and_allows_dataset_metadata(kernel, tmp_path):
    make_release(tmp_path / "assets")
    (tmp_path / "assets/dataset-metadata.json").write_text('{"id": "publication metadata"}')
    kernel.verify_release(tmp_path / "assets")


@pytest.mark.parametrize("change,match", [
    ("modified", "SHA256 mismatch"),
    ("truncated", "size mismatch"),
    ("missing", "missing=.*example.whl"),
    ("unexpected", "unexpected=.*untracked.py"),
    ("legacy", "missing release manifest.*rebuild"),
])
def test_verify_release_rejects_incomplete_or_changed_payload(kernel, tmp_path, change, match):
    make_release(tmp_path / "assets")
    path = tmp_path / "assets/wheels/example.whl"
    if change == "modified":
        path.write_bytes(b"other")  # Same size: checking size alone must not admit this file.
    elif change == "truncated":
        path.write_bytes(b"x")
    elif change == "missing":
        path.unlink()
    elif change == "unexpected":
        (tmp_path / "assets/src/untracked.py").write_text("untracked")
    else:
        (tmp_path / "assets/casmi-release.json").unlink()
    with pytest.raises(ValueError, match=match):
        kernel.verify_release(tmp_path / "assets")


@pytest.mark.parametrize("name", ["../outside", "/absolute", "src/../outside", "src//file", "src\\file",
                                 "./file", "casmi-release.json", "dataset-metadata.json"])
def test_verify_release_rejects_unsafe_manifest_paths(kernel, tmp_path, name):
    manifest = make_release(tmp_path / "assets")
    manifest["files"][name] = {"sha256": "0" * 64, "bytes": 0}
    (tmp_path / "assets/casmi-release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsafe release payload path"):
        kernel.verify_release(tmp_path / "assets")


def test_verify_release_rejects_symlinks(kernel, tmp_path):
    make_release(tmp_path / "assets")
    (tmp_path / "outside").write_text("secret")
    (tmp_path / "assets/src/escape").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="unverified symlink"):
        kernel.verify_release(tmp_path / "assets")


@pytest.mark.parametrize("name", ["casmi-assets.json", "casmi-overlay.json", "test.parquet"])
def test_find_rejects_ambiguous_datasets(kernel, monkeypatch, tmp_path, name):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    for directory in ["first", "second"]:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / name).write_text("{}")
    with pytest.raises(ValueError, match=f"ambiguous {name}"):
        kernel.find(name)


def test_missing_optional_overlay_and_required_assets(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    assert kernel.find_optional("casmi-overlay.json") is None
    with pytest.raises(FileNotFoundError, match="casmi-assets.json not found"):
        kernel.find("casmi-assets.json")


@pytest.mark.parametrize("invalid", ["assets", "overlay"])
def test_pipeline_verifies_all_bundles_before_pip_or_copy(kernel, monkeypatch, tmp_path, invalid):
    make_release(tmp_path / "assets")
    make_release(tmp_path / "overlay", "casmi-overlay.json")
    (tmp_path / invalid / "src/casmi/__init__.py").write_text("tampered")
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    calls = []
    monkeypatch.setattr(kernel.subprocess, "run", lambda *a, **kw: calls.append("run"))
    monkeypatch.setattr(kernel.shutil, "copytree", lambda *a, **kw: calls.append("copy"))
    with pytest.raises(ValueError, match="mismatch"):
        kernel.pipeline(tmp_path / "test.parquet")
    assert calls == []


def test_pipeline_verifies_once_before_install_and_copy(kernel, monkeypatch, tmp_path):
    assets, overlay = tmp_path / "assets", tmp_path / "overlay"
    make_release(assets)
    make_release(overlay, "casmi-overlay.json")
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    calls = []
    verify = kernel.verify_release

    def record_verify(root):
        calls.append(root.name)
        verify(root)

    def stop_at_copy(*args, **kwargs):
        calls.append("copy")
        raise RuntimeError("stop before model execution")

    monkeypatch.setattr(kernel, "verify_release", record_verify)
    monkeypatch.setattr(kernel.subprocess, "run", lambda *a, **kw: calls.append("pip"))
    monkeypatch.setattr(kernel.shutil, "copytree", stop_at_copy)
    with pytest.raises(RuntimeError, match="stop before model execution"):
        kernel.pipeline(tmp_path / "test.parquet")
    assert calls == ["assets", "overlay", "pip", "copy"]


def test_manifest_failure_preserves_fallback_submission(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel, "WORK", tmp_path)
    monkeypatch.setenv("CASMI_FULL", "1")
    (tmp_path / "test.parquet").touch()
    (tmp_path / "sample_submission.csv").write_text("molecule_id,smiles\n17,CCC\n18,CC\n")
    (tmp_path / "casmi-assets.json").write_text("{}")
    kernel.main()
    assert (tmp_path / "submission.csv").read_text() == "molecule_id,smiles\n17,CCO\n18,CCO\n"


def test_placeholder_does_not_require_or_execute_release(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(kernel, "INPUT", tmp_path)
    monkeypatch.setattr(kernel, "WORK", tmp_path)
    monkeypatch.delenv("CASMI_FULL", raising=False)
    monkeypatch.delenv(kernel.RERUN, raising=False)
    monkeypatch.setattr(kernel, "is_placeholder", lambda path: True)
    (tmp_path / "test.parquet").touch()
    sample = "molecule_id,smiles\n17,CCC\n"
    (tmp_path / "sample_submission.csv").write_text(sample)
    kernel.main()
    assert (tmp_path / "submission.csv").read_text() == sample
