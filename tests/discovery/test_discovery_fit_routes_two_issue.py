"""End-to-end signed payload including virtual carriers and changed bytes."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_discovery_observed_two_channel import _inputs

from scripts.discovery import fit_routes_two as release
from scripts.discovery import fit_routes_two_issue as issue
from scripts.discovery import ion_two_cut_raw as raw
from scripts.discovery import observed_bridge_channel as k1
from scripts.discovery import observed_two_channel as k2
from scripts.discovery.refit_model_data import digest, sha


def _simulate(shift, stage, monkeypatch):
    first, inv = _inputs(shift)
    old = first.source
    prior = SimpleNamespace(bridge=old, paths=raw.assign(old, inv))
    oldpin = "ab" * 32
    newpin = "ef" * 32
    source = replace(
        old,
        role="fit",
        policy="products",
        sha256=oldpin,
        menu=newpin,
        index=np.array([[2, 1], [1, 2], [0, 0]], np.int32),
    )
    virtual = k1.condition(source)
    joint = np.where(source.index == 0, -np.inf, 1.0).astype(np.float32)
    transfer = np.where(source.index == 0, -np.inf, 3.0).astype(np.float32)
    menu = SimpleNamespace(
        valid=source.index != 0,
        sha256=newpin,
        offsets=SimpleNamespace(menu=newpin, sha256=newpin, transfer=transfer, joint=joint),
    )

    def acquire(pin, *, menu_out, **kw):
        assert pin == oldpin
        menu_out["menu"] = menu
        return virtual

    monkeypatch.setattr(release.first, "load", acquire)
    monkeypatch.setattr(release.first, "N", 3)
    monkeypatch.setattr(release.first, "K", 2)
    monkeypatch.setattr(issue, "STEP", 1)
    monkeypatch.setattr(issue, "DRAWINGS", 2)
    monkeypatch.setattr(release, "ROOT", stage)
    fresh = SimpleNamespace(
        sid=old.sid[:0],
        ring_off=inv.ring_off[:1],
        ring=inv.ring[:0],
        group=inv.group[:0],
        exposure=inv.exposure[:0],
    )
    slot = np.arange(len(source.sid), dtype=np.int32)
    same = ~np.any(virtual.heavy, 1) & np.all(virtual.values == old.values[virtual.owner], (1, 2))
    prior_positions = issue.engine.first._shared(virtual.index, old.index, slot, virtual.owner, same)
    stats = {}
    merged, files = issue.draw(stage, virtual, prior, fresh, stats)
    files.update(issue.project(stage, virtual, merged, prior, prior_positions, stats))
    size = dict(n=3, positions=virtual.index.size, rows=len(inv.ring), marks=stats["assignments"])
    issue.finalize(stage, size, stats)
    for k, pin in files.items():
        assert digest(stage / k) == pin
    doc = dict(
        binding=release.binding(oldpin, newpin),
        size=size,
        files=files,
        sid=sha(virtual.sid),
        index=sha(virtual.index),
    )
    receipt = stage / "receipt.json"
    receipt.write_text(json.dumps(doc))
    receipt.chmod(0o444)
    return digest(receipt), k2.assign(virtual, inv)


@pytest.mark.slow(reason="physical JIT, complete sparse issue and authentication")
@pytest.mark.parametrize("shift", [0, 2])
def test_signed_contract_and_digest(tmp_path, monkeypatch, shift):
    pin, expected = _simulate(shift, tmp_path, monkeypatch)
    staged = {}

    class Sink:
        def __init__(self):
            self.chunks = bytearray()

        def write(self, offset, block):
            assert len(self.chunks) == offset
            self.chunks.extend(block)

    def stage(col):
        out = Sink()
        staged[col.key] = out
        return out

    archive = release.archive(pin, stage=stage)
    assert archive.staged == staged
    for (section, name), sink in staged.items():
        assert section == "paths"
        actual = getattr(archive.paths, name)
        assert not actual.flags.writeable
        np.testing.assert_array_equal(actual, getattr(expected, name))
        assert sink.chunks == actual.tobytes()
    with pytest.raises(ValueError, match="changed menu"):
        release.load("00" * 32)
    path = tmp_path / "hits"
    path.chmod(0o644)
    with pytest.raises(ValueError, match="unsafe physical"):
        release.load(pin)
    old = path.read_bytes()
    path.write_bytes(old[:-1] + bytes([old[-1] ^ 1]))
    path.chmod(0o444)
    with pytest.raises(ValueError, match="changed physical payload"):
        release.load(pin)
