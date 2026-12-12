from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import atom_challenge_issue as issue


def test_recipes_preserve_contest_and_seal_events():
    assert issue.recipe("contest") is issue.layout
    assert issue.names(issue.layout) == issue.contest.NAMES
    events = issue.recipe("events")
    spec = issue.binding(events, "test")
    assert tuple(spec["names"]) == (*issue.contest.NAMES, "separate", "count")
    assert spec["local"] == issue.literal.PINS and spec["pairs"] == issue.literal.issued.PAIRS
    assert spec["spec"] == issue.atom_lab.binding(events, None)
    assert issue.directory(events).name == "discovery_atom_events_20261212"
    with pytest.raises(ValueError, match="invalid arm"):
        issue.recipe("../events")
    with pytest.raises(ValueError, match="duplicate control"):
        issue.names(SimpleNamespace(NAME="future", CHALLENGE_CONTROLS=("base",)))


def test_controls_use_priced_state_and_blind_uses_raw():
    anchor = torch.tensor([[-31.0, -5.0], [7.0, 18.0]])
    raw = SimpleNamespace(prior=torch.full_like(anchor, 0.25))
    z = SimpleNamespace(prior=raw.prior + anchor)

    class Net:
        def scores(self, state, s, controls=False, control="joint"):
            assert s is None
            if controls:
                assert state is z
                return tuple(state.prior + i for i in range(6))
            if control == "joint":
                assert state is raw
                return 0, 0, state.prior + 6
            assert state is z
            return 0, 0, state.prior + {"separate": 7, "count": 8}[control]

    tape = issue.responses(Net(), raw, z, None, anchor, ("separate", "count"))
    expected = torch.arange(9.0)[:, None, None] + raw.prior
    assert torch.equal(tape, expected)
    assert torch.equal(issue.responses(Net(), raw, z, None, anchor, ()), expected[:7])


def fixture():
    pos = np.arange(75).reshape(5, 15)
    pos[3] = -1
    pos[4, 2:] = -1
    anchor = np.tile(-np.arange(15, dtype=float), (5, 1))
    anchor[4, 0] = anchor[4, 1]
    before = np.array([1.0, 0.5, 0.05, 0.0, 0.75])
    target = np.array([0, 1, -1, -1, 1])
    tape = np.zeros((9, 5, 15), np.float32)
    tape[2, 1, 1] = 8
    tape[7, 0, 1] = 8
    return tape, (pos, target, before, np.arange(5), {}, anchor, before.mean())


def test_paired_reads_and_unselected_credit(monkeypatch):
    def intervals(kind, family, cells, values, pairs):
        assert kind == "prospective"
        assert all(np.array_equal(v[2:], [0.05, 0.0, 0.75]) for v in values.values())
        return {k: v.mean() for k, v in values.items()}, {
            f"{a} - {b}": (values[a] - values[b]).mean() for a, b in pairs
        }

    monkeypatch.setattr(grade.contest.common, "intervals", intervals)
    tape, args = fixture()
    old = grade.contest.measure("h1", tape[:7], *args)
    assert grade.measure(issue.layout, "h1", tape[:7], *args) == old
    result = grade.measure(issue.recipe("events"), "h1", tape, *args)
    assert result["hits"] == 3
    assert result["changes"]["joint"] == dict(spoil=0, rescue=1)
    assert result["changes"]["separate"] == dict(spoil=1, rescue=0)
    assert result["ci"]["joint - separate"] == pytest.approx(0.20)
    assert result["ci"]["joint - count"] == pytest.approx(0.10)
    assert result["nll"]["joint"] < result["nll"]["count"] < result["nll"]["separate"]
    tape[8, 4, 2] = 1
    with pytest.raises(ValueError, match="bad responses"):
        grade.measure(issue.recipe("events"), "h1", tape, *args)


def test_receipt_rejects_panel_and_control_drift(monkeypatch):
    model = issue.recipe("events")
    spec = issue.binding(model, "fit")
    records = dict.fromkeys(issue.PANELS)
    arrays = SimpleNamespace(**records)
    doc = dict(allow_evaluation=False, allow_promotion=False, binding=spec, panels=records, sha256="payload")
    monkeypatch.setattr(grade, "read_receipt", lambda *args: doc)
    monkeypatch.setattr(issue.archive, "load", lambda *args: arrays)
    assert grade.read(model, "pin")[0] is doc
    del arrays.np500
    with pytest.raises(ValueError, match="incomplete panels"):
        grade.read(model, "pin")
    spec["names"].reverse()
    with pytest.raises(ValueError, match="untrusted scores"):
        grade.read(model, "pin")


def test_view_averaging_and_sparse_graph_coordinates():
    model = issue.recipe("events")
    reader = issue.layout.council.reader
    pos = np.arange(45).reshape(3, 15)
    pos[1] = -1
    pos[2, 3:] = -1
    menu = SimpleNamespace(valid=pos >= 0)
    anchor = np.where(menu.valid, -pos, 0).astype(float)
    views = [reader.Spectrum(*([torch.tensor([1.0, 9.0, 5.0]) + shift] * 4)) for shift in (0, 2)]

    class Table:
        def lengths(self, index):
            return torch.where(index < 0, 0, torch.where(index < 15, 60, 8))

        def gather(self, index, length):
            assert (self.lengths(index) <= length).all()
            return index

    class Net:
        def molecules(self, entry):
            index, zero = entry
            assert not zero.any()
            return reader.Molecule(None, index.float(), None, None, None, None)

        def scores(self, z, s, controls=False, control="joint"):
            value = z.prior.reshape(-1, 15) + s.vector[:, None]
            return (value,) * (6 if controls else 3)

    result = issue.predict(model, Net(), menu, views, Table(), pos, anchor)
    expected = np.where(menu.valid, pos + np.array([[2], [10], [6]]), 0)
    assert np.array_equal(result, np.broadcast_to(expected, (9, 3, 15)))
    pos[0, 0] = 30
    with pytest.raises(ValueError, match="foreign"):
        issue.predict(model, Net(), menu, views, Table(), pos, anchor)
