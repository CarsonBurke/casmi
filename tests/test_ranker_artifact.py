"""Inference artifacts survive interrupted fitting without mixing folds or accepting partial exports."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from casmi import ranker_artifact as artifact


class Booster:
    """A serialisable predictor; these tests exercise publication, not model training."""

    def __init__(self, model_file=None, *, value=1.0, features=("a", "b")):
        self.value, self.features = value, list(features)
        if model_file is not None:
            saved = json.loads(Path(model_file).read_text())
            self.value, self.features = saved["value"], saved["features"]

    def feature_name(self):
        return self.features

    def save_model(self, path):
        Path(path).write_text(json.dumps({"value": self.value, "features": self.features}))

    def predict(self, rows):
        return rows.sum(axis=1) * self.value


@pytest.fixture(autouse=True)
def booster(monkeypatch):
    monkeypatch.setattr(artifact.lgb, "Booster", Booster)


def store(path, *, rounds=600, folds=3):
    return artifact.RankerArtifact(path, {"inputs": {"pool": "content hash"}, "config": {"rounds": rounds}},
                                   folds, ["a", "b"])


def test_interrupt_resume_and_complete_keep_exact_predictions(tmp_path):
    fit = store(tmp_path)
    original = [Booster(value=f + 0.123456789) for f in range(3)]
    fit.save_fold(1, original[1])  # completion order differs from fold order
    assert fit.load_fold(0) is None
    assert not (tmp_path / artifact.MANIFEST).exists()
    with pytest.raises(ValueError, match="metadata"):
        artifact.load_boosters(tmp_path)
    # Resume reuses the saved fold and publishes the others concurrently.
    fit = store(tmp_path)
    assert fit.load_fold(1).value == original[1].value
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda f: fit.save_fold(f, original[f]), (0, 2)))
    fit.complete()
    loaded = artifact.load_boosters(tmp_path, allow_legacy=False)
    rows = np.array([[0.1, 1.2], [3.3, -4.4]])
    assert np.mean([b.predict(rows) for b in loaded], axis=0).tobytes() == np.mean(
        [b.predict(rows) for b in original], axis=0).tobytes()
    with pytest.raises(FileExistsError, match="already committed"):
        fit.save_fold(1, Booster(value=99))


def test_resume_rejects_other_dependencies_without_changing_weights(tmp_path):
    fit = store(tmp_path)
    fit.save_fold(0, Booster())
    before = (tmp_path / "fold0.txt").read_bytes()
    with pytest.raises(ValueError, match="receipt.config.rounds"):
        store(tmp_path, rounds=601)
    with pytest.raises(ValueError, match="features"):
        artifact.RankerArtifact(tmp_path, fit.contract["receipt"], 3, ["b", "a"])
    with pytest.raises(ValueError, match="folds"):
        store(tmp_path, folds=4)
    assert (tmp_path / "fold0.txt").read_bytes() == before


def test_incomplete_or_corrupt_fold_cannot_be_completed_or_loaded(tmp_path):
    fit = store(tmp_path)
    fit.save_fold(0, Booster())
    with pytest.raises(ValueError, match="incomplete ranker"):
        fit.complete()
    (tmp_path / "fold0.txt").write_text("corrupt")
    with pytest.raises(ValueError, match="has changed"):
        fit.load_fold(0)
    assert not (tmp_path / artifact.MANIFEST).exists()


def test_uncommitted_model_after_interruption_can_be_recomputed(tmp_path, monkeypatch):
    fit = store(tmp_path, folds=1)
    real_write = artifact.write

    def fail(*args):
        raise OSError("disk full before sidecar")

    monkeypatch.setattr(artifact, "write", fail)
    with pytest.raises(OSError, match="disk full"):
        fit.save_fold(0, Booster(value=2))
    assert fit.load_fold(0) is None
    assert (tmp_path / "fold0.txt").exists()
    assert not list(tmp_path.glob(".*.tmp"))
    monkeypatch.setattr(artifact, "write", real_write)
    resumed = store(tmp_path, folds=1)
    resumed.save_fold(0, Booster(value=2))
    resumed.complete()
    assert artifact.load_boosters(tmp_path)[0].value == 2


def test_failed_model_serialization_never_publishes_partial_file(tmp_path):
    fit = store(tmp_path)

    class FailingBooster(Booster):
        def save_model(self, path):
            Path(path).write_text("partial")
            raise OSError("write failed")

    with pytest.raises(OSError, match="write failed"):
        fit.save_fold(0, FailingBooster())
    assert not (tmp_path / "fold0.txt").exists()
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("change", ["model", "metadata", "contract", "manifest", "extra_fold"])
def test_inference_rechecks_integrity_of_complete_artifact(tmp_path, change):
    fit = store(tmp_path, folds=1)
    fit.save_fold(0, Booster())
    fit.complete()
    if change == "extra_fold":
        Booster().save_model(tmp_path / "fold1.txt")
    elif change == "model":
        Booster(value=2).save_model(tmp_path / "fold0.txt")
    else:
        path = tmp_path / {"metadata": "fold0.json", "contract": artifact.CONTRACT,
                           "manifest": artifact.MANIFEST}[change]
        value = json.loads(path.read_text())
        value["injected"] = True
        path.write_text(json.dumps(value))
    # An arbitrary extra manifest field is harmless; all contract and fold bytes remain bound.
    if change == "manifest":
        assert len(artifact.load_boosters(tmp_path)) == 1
    else:
        with pytest.raises(ValueError):
            artifact.load_boosters(tmp_path)


def test_legacy_weights_readable_but_cannot_be_adopted_for_resume(tmp_path):
    for f in range(3):
        Booster(value=f).save_model(tmp_path / f"fold{f}.txt")
    assert [b.value for b in artifact.load_boosters(tmp_path)] == [0, 1, 2]
    with pytest.raises(ValueError, match="no completion manifest"):
        artifact.load_boosters(tmp_path, allow_legacy=False)
    with pytest.raises(ValueError, match="unmanaged"):
        store(tmp_path)
    assert not (tmp_path / artifact.CONTRACT).exists()
    (tmp_path / "fold1.txt").unlink()
    with pytest.raises(ValueError, match="incomplete ranker"):
        artifact.load_boosters(tmp_path)


def test_feature_contract_and_fold_indices_are_checked(tmp_path):
    fit = store(tmp_path, folds=1)
    with pytest.raises(ValueError, match="other features"):
        fit.save_fold(0, Booster(features=["b", "a"]))
    for index in (-1, 1, True):
        with pytest.raises(ValueError, match="fold must"):
            fit.load_fold(index)


def test_legacy_folds_must_share_feature_order(tmp_path):
    Booster().save_model(tmp_path / "fold0.txt")
    Booster(features=["b", "a"]).save_model(tmp_path / "fold1.txt")
    with pytest.raises(ValueError, match="inconsistent features"):
        artifact.load_boosters(tmp_path)


def test_same_contract_overlapping_publication_is_safe(tmp_path):
    first, second = store(tmp_path, folds=1), store(tmp_path, folds=1)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda fit: fit.save_fold(0, Booster(value=1.5)), (first, second)))
    first.complete()
    before = (tmp_path / "fold0.txt").read_bytes()
    with pytest.raises(FileExistsError, match="other weights"):
        second.save_fold(0, Booster(value=2.5))
    assert (tmp_path / "fold0.txt").read_bytes() == before
    assert artifact.load_boosters(tmp_path)[0].value == 1.5


def test_publication_syncs_contract_model_record_and_manifest(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(artifact.os, "fsync", lambda fd: synced.append(fd))
    fit = store(tmp_path, folds=1)
    assert len(synced) == 2  # contract bytes and directory
    fit.save_fold(0, Booster())
    assert len(synced) == 5  # staged model, sidecar and directory
    fit.complete()
    assert len(synced) == 7  # completion manifest and directory
