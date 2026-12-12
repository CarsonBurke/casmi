"""Small fixtures for the V35 transfer and four-arm score archive."""

import json

import numpy as np
import pytest

from scripts.v35 import slates


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    projection = tmp_path / "input"
    projection.mkdir()
    fit = tmp_path / "fit"
    fit.mkdir()
    monkeypatch.setattr(slates.grid, "ROOT", projection)
    monkeypatch.setattr(slates, "FIT", fit)
    monkeypatch.setattr(slates, "ROOT", tmp_path / "out")
    for name, n in (("SCANS", 3), ("INSTANCES", 6), ("PEAKS", 6), ("SLOTS", 4)):
        monkeypatch.setattr(slates, name, n)

    def arrays(path, **contents):
        files = {}
        for key, value in contents.items():
            filename = key + ".npy"
            np.save(path / filename, value)
            files[filename] = slates.digest(path / filename)
        return files

    def sign(path, **meta):
        r = path / "receipt.json"
        r.write_text(json.dumps(meta))
        return slates.digest(r)

    hashes = arrays(
        projection,
        scan_ids=[0, 0, 1, 1, 2, 2],
        rows=[4, 5, 4, 5, 5, 8],
        off=[0, 2, 4, 4, 4, 5, 6],
        slot_off=[0, 2, 4, 5, 6],
        slot_instance=[0, 2, 1, 3, 5, 4],
    )
    project_sha = sign(
        projection,
        schema=slates.grid.SCHEMA,
        files=hashes,
        allow_promotion=False,
        coverage={"slots_with_scans": 4},
        slots="fixture",
    )
    monkeypatch.setattr(slates, "PROJECTION", project_sha)
    domains = projection / "physics_domains"
    domains.mkdir()
    monkeypatch.setattr(slates.domains, "ROOT", domains)
    evidence = arrays(domains, obs=np.ones((6, 16), np.float32), **{"global": np.zeros((6, 4), np.float32)})
    physics_sha = sign(
        domains,
        files=evidence,
        schema=slates.domains.SCHEMA,
        parent=slates.domains.PARENT,
        mapper=slates.domains.MAPPER,
        projection=project_sha,
        training=slates.tape.TRAINING,
        forward=slates.tape.FORWARD,
        obs_channels=slates.tape.OBS,
        global_channels=slates.tape.GLOBAL,
        allow_promotion=False,
        domain_id=[0] * 1315 + [1] * 330 + [2] * 408,
    )
    monkeypatch.setattr(slates, "PHYSICS", physics_sha)
    model = projection / "model_domains"
    model.mkdir()
    model_sha = sign(
        model,
        slots="fixture",
        physics=physics_sha,
        projection=project_sha,
        forward=slates.tape.FORWARD,
        allow_promotion=False,
        schema=slates.SCHEMA,
        direction="higher",
    )
    monkeypatch.setattr(slates, "MODEL", model_sha)
    (fit / "weights.pt").write_bytes(b"fixed")
    fit_sha = sign(
        fit,
        schema="casmi.v35.fit.v1",
        role="fit",
        arms=slates.ARMS,
        allow_promotion=False,
        weights=slates.digest(fit / "weights.pt"),
    )
    return fit_sha


def test_transfer_preserves_zero_peaks_and_copy_on_write(inputs):
    data = slates.transfer()
    assert list(data) == ["start", "ion_off", "obs", "global"]
    assert data["start"].tolist() == [0, 2, 4, 6]
    assert data["ion_off"].tolist() == [0, 2, 4, 4, 4, 5, 6]
    data["obs"][0, 0] = 0
    assert slates.transfer()["obs"][0, 0] == 1


def test_transfer_rejects_evidence_change(inputs):
    (slates.domains.ROOT / "obs.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="content mismatch"):
        slates.transfer()


@pytest.mark.parametrize(
    ("ids", "rows", "off"),
    [
        ([0, 2], [4, 5], [0, 0, 0]),  # missing acquisition
        ([0, 0], [4, 4], [0, 2, 4]),  # repeated drawing
        ([0, 0], [4, 5], [0, 2, 3]),  # candidate-specific observed peak count
        ([0, 1], [4, 4], [0, 49, 50]),  # over cap
    ],
)
def test_boundaries_rejects_corrupt_geometry(ids, rows, off):
    with pytest.raises(ValueError):
        slates.boundaries(np.array(ids), np.array(rows), np.array(off))


def scores():
    return {k: np.arange(6, dtype=np.float64) + i for i, k in enumerate(reversed(slates.ARMS))}


def test_issue_keeps_raw_mean_order_and_rejects_existing_export(inputs, monkeypatch):
    from scripts.v34 import slate_judge_tapes as judge

    monkeypatch.setattr(judge, "PROJECTION", slates.PROJECTION)
    sha = slates.issue(scores(), inputs)
    meta, data = judge.read_scores(slates.ROOT / "receipt.json", sha, "fixture", np.ones(4, bool))
    assert meta["fit"] == inputs and meta["model"] == slates.MODEL and meta["physics"] == slates.PHYSICS
    assert tuple(data) == slates.ARMS
    for j, k in enumerate(reversed(slates.ARMS)):
        np.testing.assert_array_equal(data[k], np.array([1, 2, 5, 4]) + j)
    with pytest.raises(FileExistsError):
        slates.issue(scores(), inputs)


def test_modified_weights_or_wrong_receipt_never_publishes(inputs):
    with pytest.raises(ValueError, match="receipt"):
        slates.issue(scores(), "0" * 64)
    (slates.FIT / "weights.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights"):
        slates.issue(scores(), inputs)
    assert not slates.ROOT.exists()


@pytest.mark.parametrize(
    "bad",
    [np.zeros(6, np.float32), np.zeros((6, 1)), np.zeros(5), np.array([0.0, 1.0, np.inf, 2.0, 3.0, 4.0])],
)
def test_every_model_score_required(inputs, bad):
    tape = scores()
    del tape["unary"]
    with pytest.raises(ValueError, match="menu"):
        slates.issue(tape, inputs)
    tape["unary"] = bad
    with pytest.raises(ValueError, match="unary"):
        slates.issue(tape, inputs)
    assert not slates.ROOT.exists()
