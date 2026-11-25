"""scripts/kaggle/derive_bundle.py: a staged release derived from another by replacing named files."""

import hashlib
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("derive_bundle", Path(__file__).parents[1] / "scripts/kaggle/derive_bundle.py")
derive_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(derive_bundle)


def test_a_source_mounted_read_only_derives_and_only_the_named_file_changes(tmp_path):
    source = tmp_path / "data/kaggle/casmi-writer-x"
    derive_bundle.publish(source, lambda staging: [
        (staging / "src/casmi").mkdir(parents=True),
        (staging / "src/casmi/cuda_graph.py").write_text("old\n"),
        (staging / "src/casmi/serve.py").write_text("kept\n"),
        (staging / "casmi-writer.json").write_text("{}\n")])
    for path in (source, *source.rglob("*")):  # as local_e2e.sh leaves a mount during its run
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    fix = tmp_path / "cuda_graph.py"
    fix.write_text("new\n")
    try:
        out = derive_bundle.derive(source, "casmi-writer-x-nr", {"src/casmi/cuda_graph.py": fix}, tmp_path / "data")
    finally:
        for path in (source, *source.rglob("*")):
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    assert (out / "src/casmi/cuda_graph.py").read_text() == "new\n"
    assert (out / "src/casmi/serve.py").read_text() == "kept\n"
    header = json.loads((out / "casmi-writer.json").read_text())
    assert header["derived"]["replaced"] == {"src/casmi/cuda_graph.py": derive_bundle.digest(fix)}
    files = json.loads((out / "casmi-release.json").read_text())["files"]
    assert files["src/casmi/cuda_graph.py"]["sha256"] == derive_bundle.digest(fix)
    assert json.loads((out / "dataset-metadata.json").read_text())["id"] == "marvintmb/casmi-writer-x-nr"
    assert os.access(out / "src/casmi/serve.py", os.W_OK)


def _overlay_and_catalogue(tmp_path: Path, built_from: str) -> tuple[Path, Path]:
    source = tmp_path / "data/kaggle/casmi-overlay-x"
    derive_bundle.publish(source, lambda staging: [
        (staging / "src/casmi").mkdir(parents=True), (staging / "src/casmi/submit.py").write_text("old\n"),
        (staging / "casmi-overlay.json").write_text("{}\n")])
    assets = tmp_path / "data/kaggle/assets"
    assets.mkdir(parents=True)
    (assets / "casmi-release.json").write_text(json.dumps({"files": {derive_bundle.DB: {"sha256": "a5" * 32}}}))
    catalogue = tmp_path / "catalogue"
    catalogue.mkdir()
    (catalogue / derive_bundle.CATALOGUE_MANIFEST).write_text(json.dumps({"catalogue_sha256": built_from}))
    return source, catalogue


def test_an_overlay_is_pinned_to_an_inverse_catalogue_of_the_database_it_serves(tmp_path):
    source, catalogue = _overlay_and_catalogue(tmp_path, "a5" * 32)
    out = derive_bundle.derive(source, "casmi-overlay-x-cat", {}, tmp_path / "data", catalogue)
    header = json.loads((out / "casmi-overlay.json").read_text())
    assert header["inverse_catalogue_sha256"] == derive_bundle.digest(catalogue / derive_bundle.CATALOGUE_MANIFEST)
    assert header["derived"]["inverse_catalogue_sha256"] == header["inverse_catalogue_sha256"]


def test_deriving_analog_source_rebinds_its_receipt_without_changing_native_digest(tmp_path):
    data = tmp_path / "data"
    source = data / "kaggle/overlay"
    rel = derive_bundle.ANALOG_SOURCE
    native = "TOL_DA = 0.02\n\ndef analog_features(x):\n    return x\n"
    binding = {"native_sha256": "native", "served_sha256": hashlib.sha256(native.encode()).hexdigest(),
               "differs_in": ["prior_feature"]}
    header = {"entropy_reference": {"search_equivalent": {"casmi/analogs.py": binding}}}

    def build(staging):
        (staging / rel).parent.mkdir(parents=True)
        (staging / rel).write_text(native)
        (staging / "casmi-overlay.json").write_text(json.dumps(header))

    derive_bundle.publish(source, build)
    candidate = tmp_path / "analogs.py"
    candidate.write_text(native.replace("return x", "return x + 1"))
    ready = derive_bundle.derive(source, "safe", {rel: candidate}, data)
    got = json.loads((ready / "casmi-overlay.json").read_text())["entropy_reference"]["search_equivalent"]["casmi/analogs.py"]
    assert got == {"native_sha256": "native", "served_sha256": derive_bundle.digest(candidate),
                   "differs_in": ["analog_features", "prior_feature"]}
    candidate.write_text(native.replace("0.02", "0.2"))
    with pytest.raises(ValueError, match="beyond the feature side"):
        derive_bundle.derive(source, "unsafe", {rel: candidate}, data)


def test_an_inverse_catalogue_of_another_database_is_refused(tmp_path):
    source, catalogue = _overlay_and_catalogue(tmp_path, "b6" * 32)
    try:
        derive_bundle.derive(source, "casmi-overlay-x-cat", {}, tmp_path / "data", catalogue)
    except SystemExit as error:
        assert "built from database b6b6b6b6" in str(error)
    else:
        raise AssertionError("a catalogue of another database must be refused")
    assert not (tmp_path / "data/kaggle/casmi-overlay-x-cat").exists()


def test_every_replace_flag_is_derived_not_only_the_last(monkeypatch, tmp_path):
    """`--replace` given once per file (as the usage shows) and once for several: all of them reach `derive` (a
    repeated flag once kept only its last, deriving an overlay with the other fixes silently missing)."""
    seen = {}
    monkeypatch.setattr(derive_bundle, "derive", lambda source, slug, replace, *rest: seen.update(replace))
    monkeypatch.setattr(sys, "argv", ["derive_bundle.py", str(tmp_path), "x", "--replace", "a.py=/f/a", "b.py=/f/b",
                                      "--replace", "c.py=/f/c"])
    derive_bundle.main()
    assert seen == {"a.py": Path("/f/a"), "b.py": Path("/f/b"), "c.py": Path("/f/c")}


def test_only_the_releases_own_files_are_derived_and_a_changed_one_is_refused(tmp_path):
    source = tmp_path / "data/kaggle/casmi-writer-x"
    derive_bundle.publish(source, lambda staging: [
        (staging / "src/casmi").mkdir(parents=True), (staging / "src/casmi/serve.py").write_text("kept\n"),
        (staging / "casmi-writer.json").write_text("{}\n")])
    (source / "src/casmi/__pycache__").mkdir()  # written by an import of the staged tree after it was published
    (source / "src/casmi/__pycache__/serve.cpython-312.pyc").write_bytes(b"stale")
    fix = tmp_path / "serve.py"
    fix.write_text("new\n")
    out = derive_bundle.derive(source, "casmi-writer-x-fix", {"src/casmi/serve.py": fix}, tmp_path / "data")
    assert not (out / "src/casmi/__pycache__").exists()
    assert set(json.loads((out / "casmi-release.json").read_text())["files"]) == {"src/casmi/serve.py", "casmi-writer.json"}
    (source / "casmi-writer.json").write_text('{"edited": true}\n')
    try:
        derive_bundle.derive(source, "casmi-writer-x-fix2", {"src/casmi/serve.py": fix}, tmp_path / "data")
    except SystemExit as refusal:
        assert "is not the file its release lists" in str(refusal)
    else:
        raise AssertionError("a source file changed since its release was derived")


def test_a_writer_release_gets_a_reduced_commit_run_pinned_to_the_visible_test(tmp_path):
    source = tmp_path / "data/kaggle/casmi-writer-x"
    derive_bundle.publish(source, lambda staging: [
        (staging / "src/casmi").mkdir(parents=True), (staging / "src/casmi/serve.py").write_text("kept\n"),
        (staging / "casmi-writer.json").write_text('{"run": "r"}\n')])
    visible = tmp_path / "data/raw/competition/test.parquet"
    visible.parent.mkdir(parents=True)
    visible.write_bytes(b"visible")
    out = derive_bundle.derive(source, "casmi-writer-x-cq", {}, tmp_path / "data", commit_queries=16)
    header = json.loads((out / "casmi-writer.json").read_text())
    assert header["run"] == "r"
    assert header["commit_queries"] == {"molecules": 16, "test_sha256": derive_bundle.digest(visible)}
    assert (out / "src/casmi/serve.py").read_text() == "kept\n"
    for bad in (0, -1):
        try:
            derive_bundle.derive(source, f"casmi-writer-x-cq{-bad}", {}, tmp_path / "data", commit_queries=bad)
        except SystemExit as refusal:
            assert "positive count" in str(refusal)
        else:
            raise AssertionError("a non-positive commit count was accepted")
