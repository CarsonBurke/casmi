"""Release staging rejects partial models and publishes independent verified snapshots."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def builder():
    spec = importlib.util.spec_from_file_location("casmi_build_assets_test", ROOT / "kaggle/build_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_snapshot_does_not_follow_live_file_edits(builder, tmp_path):
    live = tmp_path / "live.txt"
    live.write_text("original")
    release = tmp_path / "release"
    builder.publish(release, lambda target: builder.snapshot(live, target / "model.txt"))
    manifest = json.loads((release / builder.RELEASE).read_text())
    assert manifest["format"] == "casmi.release.v1"
    assert manifest["files"] == {"model.txt": builder.file_digest(release / "model.txt")}
    assert live.stat().st_ino != (release / "model.txt").stat().st_ino
    live.write_text("modified")
    assert (release / "model.txt").read_text() == "original"


def test_failed_stage_preserves_release_and_success_preserves_backup(builder, tmp_path):
    release = tmp_path / "release"
    builder.publish(release, lambda target: (target / "model").write_text("old"))
    previous = (release / builder.RELEASE).read_bytes()

    def fail(target):
        (target / "model").write_text("partial")
        raise ValueError("failed gate")

    with pytest.raises(ValueError, match="failed gate"):
        builder.publish(release, fail)
    assert (release / "model").read_text() == "old"
    assert (release / builder.RELEASE).read_bytes() == previous
    assert not list(tmp_path.glob(".release.staging-*"))
    builder.publish(release, lambda target: (target / "model").write_text("new"))
    backup, = tmp_path.glob("release.previous-*")
    assert (backup / "model").read_text() == "old"
    assert (release / "model").read_text() == "new"


def test_mutating_source_during_copy_aborts_release(builder, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_text("original")
    run = builder.subprocess.run

    def copy_then_modify(*args, **kwargs):
        result = run(*args, **kwargs)
        source.write_text("modified")
        return result

    monkeypatch.setattr(builder.subprocess, "run", copy_then_modify)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        builder.publish(tmp_path / "release", lambda target: builder.snapshot(source, target / "model"))
    assert not (tmp_path / "release").exists()


def test_legacy_export_requires_exact_explicit_fold_count(builder, tmp_path, monkeypatch):
    for fold in range(4):
        (tmp_path / f"fold{fold}.txt").write_text("fixture")
    monkeypatch.setattr(builder, "load_boosters", lambda *args, **kwargs: pytest.fail("loaded incomplete ensemble"))
    with pytest.raises(ValueError, match="explicit --legacy-folds"):
        builder.validate_ranker(tmp_path, None)
    with pytest.raises(ValueError, match="declared 5 folds"):
        builder.validate_ranker(tmp_path, 5)
    (tmp_path / "fold4.txt").write_text("fixture")
    monkeypatch.setattr(builder, "load_boosters", lambda *args, **kwargs: [object()] * 5)
    result = builder.validate_ranker(tmp_path, 5)
    assert result == {"folds": 5, "kind": "legacy", "producer_provenance": "unavailable; explicit fold count only"}


def test_managed_incomplete_ranker_rejected_even_with_legacy_override(builder, tmp_path):
    # A managed directory can never fall back to accepting an arbitrary partial fold set.
    (tmp_path / "contract.json").write_text(json.dumps({"format": "casmi.ranker.v1", "folds": 5,
                                                        "features": ["x"], "receipt": {}}))
    (tmp_path / "fold0.txt").write_text("partial")
    with pytest.raises(ValueError, match="metadata"):
        builder.validate_ranker(tmp_path, 1)


def test_prior_overlay_has_verified_source_and_rejects_path_escape(builder, tmp_path, monkeypatch):
    (tmp_path / "src/casmi").mkdir(parents=True)
    (tmp_path / "src/casmi/__init__.py").write_text("fixture = 1\n")
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    builder.stage_overlay("prior", None, None, None, None, "prior", [])
    release = tmp_path / "data/kaggle/prior"
    manifest = json.loads((release / builder.RELEASE).read_text())
    assert set(manifest["files"]) == {"src/casmi/__init__.py", "casmi-overlay.json"}
    with pytest.raises(ValueError, match="single dataset"):
        builder.stage_overlay("../escape", None, None, None, None, "prior", [])
    with pytest.raises(ValueError, match="repository-relative"):
        builder.stage_overlay("prior", None, None, None, None, "prior", ["../escape"])


@pytest.mark.parametrize("mutation", ["change_first", "add_file", "delete_first"])
def test_tree_snapshot_rejects_changes_outside_current_file(builder, tmp_path, monkeypatch, mutation):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a").write_text("first")
    (source / "b").write_text("second")
    run = builder.subprocess.run

    def copy_then_modify(command, **kwargs):
        result = run(command, **kwargs)
        if Path(command[-2]).name == "b":
            if mutation == "change_first":
                (source / "a").write_text("mutated")
            elif mutation == "add_file":
                (source / "c").write_text("added")
            else:
                (source / "a").unlink()
        return result

    monkeypatch.setattr(builder.subprocess, "run", copy_then_modify)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        builder.publish(tmp_path / "release", lambda target: builder.snapshot(source, target / "source"))
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("data", ["data/models/ranker", "data/models", "data", "data/kaggle/other"])
def test_overlay_data_cannot_override_validated_models_or_include_release_tree(builder, data):
    with pytest.raises(ValueError, match="repository-relative"):
        builder.stage_overlay("fixture", None, None, None, None, "prior", [data])


def test_source_symlink_directory_and_staged_symlink_rejected(builder, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "nested").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink directory"):
        builder.snapshot(source, tmp_path / "copied")
    with pytest.raises(ValueError, match="non-regular"):
        builder.publish(tmp_path / "release", lambda target: (target / "link").symlink_to(source))
    with pytest.raises(ValueError, match="must not supply"):
        builder.publish(tmp_path / "release", lambda target: (target / builder.RELEASE).write_text("stale"))


def test_second_publication_rename_failure_restores_previous_release(builder, tmp_path, monkeypatch):
    release = tmp_path / "release"
    builder.publish(release, lambda target: (target / "model").write_text("old"))
    previous = (release / builder.RELEASE).read_bytes()
    rename = Path.rename

    def fail_publication(path, destination):
        if path.name.startswith(".release.staging-"):
            raise OSError("injected publication failure")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_publication)
    with pytest.raises(OSError, match="injected publication"):
        builder.publish(release, lambda target: (target / "model").write_text("new"))
    assert (release / "model").read_text() == "old"
    assert (release / builder.RELEASE).read_bytes() == previous
    assert not list(tmp_path.glob("release.previous-*"))


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "", ".", ".."])
def test_inverse_name_cannot_escape_model_destination(builder, name):
    with pytest.raises(ValueError, match="nonempty labels"):
        builder.inverse_path(name)


@pytest.mark.parametrize("specifications", [["a.pt", "b.pt"], ["a.pt", "x=b.pt", "x=c.pt"]])
def test_duplicate_inverse_specs_fail_before_build(builder, monkeypatch, specifications):
    monkeypatch.setattr("sys.argv", ["build_assets.py", "--inverse", *specifications, "--ranker", "ranker"])
    monkeypatch.setattr(builder, "publish", lambda *args: pytest.fail("published duplicate specifications"))
    with pytest.raises(SystemExit):
        builder.main()


def test_file_symlink_retarget_and_restore_during_snapshot_is_detected(builder, tmp_path, monkeypatch):
    original, different = tmp_path / "original", tmp_path / "different"
    original.write_text("original")
    different.write_text("different")
    source = tmp_path / "source"
    source.symlink_to(original)
    run = builder.subprocess.run

    def retarget_copy_restore(command, **kwargs):
        source.unlink()
        source.symlink_to(different)
        command[-2] = str(source.resolve())
        result = run(command, **kwargs)
        source.unlink()
        source.symlink_to(original)
        return result

    monkeypatch.setattr(builder.subprocess, "run", retarget_copy_restore)
    with pytest.raises(ValueError, match="changed while snapshotting"):
        builder.snapshot(source, tmp_path / "snapshot")
