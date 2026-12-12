"""Keep signed output and original reader separate even under a failed install."""

from __future__ import annotations

import hashlib
import json
import shutil

import pytest

from scripts.discovery import deployment_inverse_overlay as overlay


@pytest.fixture
def setup(tmp_path, monkeypatch):
    stage, models = tmp_path / "stage", tmp_path / "parameters"
    stage.mkdir()
    models.mkdir()
    (stage / "structure.pt").write_bytes(b"immutable")
    monkeypatch.setattr(overlay, "_parent", lambda: {"runtime": overlay.RUNTIME})
    monkeypatch.setattr(overlay.release, "ROOT", models)
    monkeypatch.setattr(overlay.disk, "clone", lambda a, b, **kwargs: shutil.copy(a, b))
    entries = {}
    for arm in overlay.release.ARMS:
        source = models / f"{arm}.pt"
        source.write_bytes(arm.encode())
        source.chmod(0o400)
        entries[arm] = dict(weights=hashlib.sha256(arm.encode()).hexdigest(), bytes=len(arm))

    def verify(pin):
        assert pin == overlay.release.PIN
        return dict(contract={"donor": "donor"}, sources="sources", models=entries)

    monkeypatch.setattr(overlay.release, "verify", verify)
    return stage, models, entries


@pytest.mark.parametrize("arm", ["mixed", "balanced"])
def test_exactly_one_overlay(setup, arm):
    stage, _, entries = setup
    digest, ancestry = overlay.install(stage, arm)
    assert ancestry["weights"] == digest == entries[arm]["weights"]
    assert ancestry["arm"] == arm and ancestry["deployment_only"]
    assert not ancestry["allow_promotion"] and not ancestry["allow_evaluation"]
    assert json.loads(json.dumps(ancestry)) == ancestry
    target = stage / "inverse.pt"
    assert target.read_bytes() == arm.encode() and target.stat().st_nlink == 1
    assert (stage / "structure.pt").read_bytes() == b"immutable"
    with pytest.raises(ValueError, match="occupied"):
        overlay.install(stage, "mixed")
    assert target.read_bytes() == arm.encode()


def test_refuse_foreign_state_or_stage(setup):
    stage, models, _ = setup
    link = stage.with_name("alias")
    link.symlink_to(stage)
    for root in (link, models):
        with pytest.raises(ValueError, match="invalid inverse"):
            overlay.install(root, "balanced")
    for choice in ("structure", "", "../mixed", ["mixed", "balanced"]):
        with pytest.raises(ValueError, match="one production"):
            overlay.install(stage, choice)
    (stage / "inverse.pt").symlink_to(stage / "missing")
    with pytest.raises(ValueError, match="occupied"):
        overlay.install(stage, "balanced")


@pytest.mark.parametrize("change", ["weights", "bytes", "mode"])
def test_discard_untrusted_copy(setup, change):
    stage, models, entries = setup
    if change == "mode":
        (models / "mixed.pt").chmod(0o600)
    else:
        entries["mixed"][change] = entries["balanced"][change]
    with pytest.raises(ValueError, match="changed staged"):
        overlay.install(stage, "mixed")
    assert list(stage.iterdir()) == [stage / "structure.pt"]


def test_refuse_untrusted_parent(setup, monkeypatch):
    stage, _, _ = setup

    def mismatch():
        raise ValueError("foreign reader")

    monkeypatch.setattr(overlay, "_parent", mismatch)
    with pytest.raises(ValueError, match="foreign reader"):
        overlay.install(stage, "balanced")
    assert list(stage.iterdir()) == [stage / "structure.pt"]
