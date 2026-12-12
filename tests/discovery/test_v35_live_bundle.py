"""Package checks use synthetic V34 payloads and newly initialized V35 heads."""

import dataclasses
import json
import runpy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_v35_live_stage import ROOT, digest
from test_v35_live_stage import inputs as inputs

from casmi import disk
from scripts.v34 import raw_reader
from scripts.v35 import live_bundle, live_stage


@pytest.fixture(autouse=True)
def clone_tmpfs(monkeypatch):
    monkeypatch.setattr(disk, "clone", partial(disk.clone, fallback=True))


@pytest.fixture
def bridge(tmp_path, inputs):
    parent = tmp_path / "bridge"
    pin = inputs.api.stage(inputs.raw, inputs.fit, parent, source=ROOT)["manifest_sha256"]
    # The test-only launcher trusts the just-generated parent. Production
    # has no mechanism to override the trust anchor.
    source = Path(live_bundle.__file__).read_text()
    assert source.count(live_bundle.PARENT_SHA) == 1
    loader = tmp_path / "loader.py"
    loader.write_text(source.replace(live_bundle.PARENT_SHA, pin))
    api = SimpleNamespace(**runpy.run_path(str(loader)))
    return parent, pin, api


def test_repeatable_extension_and_stage_preserve_frozen_inputs(tmp_path, bridge, monkeypatch, inputs):
    parent, pin, api = bridge
    old = raw_reader.inventory(parent)
    first, second = tmp_path / "first", tmp_path / "second"
    one = api.extend(parent, first, source=ROOT)
    monkeypatch.setattr(live_stage, "stage", inputs.api.stage)
    two = api.stage(inputs.raw, inputs.fit, second, source=ROOT)
    assert one == two
    assert old == raw_reader.inventory(parent)
    assert digest(parent / api.MANIFEST) == digest(first / api.PARENT) == pin
    manifest = api.verify(first, one["manifest_sha256"])
    assert manifest["files"] == raw_reader.inventory(first)
    assert manifest["bridge"]["arms"] == ["unary", "pooled", "full", "context"]
    assert manifest["bundle"]["allow_promotion"] is False
    assert old.items() <= manifest["files"].items()
    assert len(manifest["files"]) + 1 == one["files"]
    assert sum(p.stat().st_size for p in first.rglob("*") if p.is_file()) == one["bytes"]
    monkeypatch.setattr(raw_reader, "PINS", {name: old[name] for name in raw_reader.PINS})
    raw_reader.verify(first, one["manifest_sha256"])
    with pytest.raises(FileExistsError):
        api.extend(parent, first, source=ROOT)
    with pytest.raises(ValueError, match="destination inside"):
        api.extend(parent, parent / "first", source=ROOT)
    with pytest.raises(ValueError, match="wrong parent"):
        live_bundle.extend(parent, tmp_path / "third", source=ROOT)


def test_writer_projection_keeps_literal_schema_without_generator(tmp_path, bridge):
    from casmi.v33 import live_writer

    parent, _, api = bridge
    output = tmp_path / "runtime"
    api.extend(parent, output, source=ROOT)
    schema = runpy.run_path(str(output / api.WRITER))
    assert schema["_RAW"] == live_writer._RAW
    assert schema["_OPTIONAL"] == live_writer._OPTIONAL
    assert "LiveWriter" not in schema
    expected = [(f.name, f.type) for f in dataclasses.fields(live_writer.Proposal)]
    assert [(f.name, f.type) for f in dataclasses.fields(schema["Proposal"])] == expected


@pytest.mark.parametrize(
    "name,change",
    [
        ("scripts/v35/live_store.py", "edit"),
        ("scripts/v35/live_roster.py", "delete"),
        ("scripts/discovery/live_inverse.py", "link"),
        ("scripts/v35/wide_plan.py", "delete"),
        ("scripts/v35/live_wide_roster.py", "edit"),
        ("casmi/v33/live_writer.py", "edit"),
        ("v35_manifest.json", "edit"),
        ("assets/forward.pt", "delete"),
        ("assets/v35_weights.pt", "edit"),
        ("scripts/discovery/other.py", "extra"),
    ],
)
def test_drift_rejected_before_cache_or_prediction(tmp_path, bridge, name, change):
    parent, _, api = bridge
    output, cache = tmp_path / "runtime", tmp_path / "cache"
    pin = api.extend(parent, output, source=ROOT)["manifest_sha256"]
    path = output / name
    if change in ("delete", "link"):
        path.unlink()
        if change == "link":
            path.symlink_to(ROOT / name)
    else:
        path.write_text("changed")
    with pytest.raises(ValueError, match="linked|changed|missing|unexpected|bridge"):
        api.load(output, pin, cache=cache)
    assert not cache.exists()


def test_issuer_cannot_relabel_changed_supplement(tmp_path, bridge):
    parent, _, api = bridge
    output = tmp_path / "runtime"
    pin = api.extend(parent, output, source=ROOT)["manifest_sha256"]
    manifest = output / api.MANIFEST
    forged = json.loads(manifest.read_bytes())
    name = "scripts/discovery/direct_issue.py"
    (output / name).write_bytes(b"changed")
    forged["files"][name] = digest(output / name)
    manifest.write_bytes(api._encoded(forged))
    with pytest.raises(ValueError, match="changed bundle manifest"):
        api.verify(output, pin)
    with pytest.raises(ValueError, match="changed lineage"):
        api.verify(output, digest(manifest))


def test_broken_parent_does_not_publish_or_write_through_link(tmp_path, bridge):
    parent, _, api = bridge
    external, output = tmp_path / "untouched", tmp_path / "runtime"
    external.mkdir()
    (parent / "scripts/discovery").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        api.extend(parent, output, source=ROOT)
    assert not output.exists()
    assert not list(external.iterdir())
    (parent / "scripts/discovery").unlink()
    (parent / "assets/forward.pt").write_bytes(b"stale")
    with pytest.raises(ValueError, match="forward.pt"):
        api.extend(parent, output, source=ROOT)
    assert not output.exists()


def test_isolation_guards(tmp_path, bridge):
    parent, _, api = bridge
    output = tmp_path / "runtime"
    pin = api.extend(parent, output, source=ROOT)["manifest_sha256"]
    with pytest.raises(ValueError, match="external cache"):
        api.load(output, pin, cache=output / "cache")
    with pytest.raises(ValueError, match="mixed source tree"):
        api.load(output, pin, cache=tmp_path / "cache")
    with pytest.raises(ValueError, match="boolean wide"):
        api.load(output, pin, cache=tmp_path, wide=1)
    runtime = api.Runtime(output, tmp_path, None, None)
    with pytest.raises(ValueError, match="outside the bundle"):
        runtime.submit(None, output / "bad.csv", (), inverse=None, writer=None, search=None, issuer=None)
