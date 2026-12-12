"""An objective-only comparison cannot change the inventory or input dimensions."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.discovery as discovery
from casmi.inverse import capacity
from scripts.discovery import catalogue_trial as trial
from scripts.discovery import join_issue as issue


class Fence:
    def __init__(self):
        self.ready = False

    def record(self):
        assert not self.ready
        self.ready = True

    def synchronize(self):
        assert self.ready
        self.ready = False


@pytest.mark.parametrize("length", [3, 8, 13, 27, 30])
def test_overlapped_transfer_order_including_final_short_block(length):
    source = torch.arange(length, dtype=torch.float32)
    buf = torch.empty(2, 4)
    events = Fence(), Fence()
    # The caller consumes each view synchronously before requesting the next.
    chunks = [part.copy() for part in trial._staged(source.split(4), buf, events)]
    np.testing.assert_array_equal(np.concatenate(chunks), source.numpy())
    assert not any(e.ready for e in events)


def test_candidate_width_is_pinned_to_structure():
    with torch.device("meta"):
        models = {k: capacity.make("structure", 65536) for k in issue.NAMES}
        issue.validate_models(models)
        models["both"] = capacity.make("wide", 65536)
        with pytest.raises(ValueError, match="changed Structure"):
            issue.validate_models(models)
        models["both"] = capacity.make("adaptive", 69632)
        with pytest.raises(ValueError, match="changed Structure"):
            issue.validate_models(models)


@pytest.fixture
def source(monkeypatch, tmp_path):
    path = tmp_path / "model.py"
    path.write_text("training")
    joins = SimpleNamespace(RECEIPT_SHA="c" * 64)
    cfg = dict(
        base=issue.isomer_fit.contract(),
        arms=list(issue.NAMES),
        counterjoin=joins.RECEIPT_SHA,
        rotation="rotation",
        trainer=issue.data.digest(path),
    )
    model = SimpleNamespace(ARMS=issue.NAMES, contract=lambda: cfg, DRIVER=path)
    parent = dict(
        rotation="rotation", shape=[5, 11], contract="original", owners="axis", allow_promotion=False
    )
    monkeypatch.setattr(discovery, "join_fit", model, raising=False)
    monkeypatch.setattr(discovery, "counterjoin", joins, raising=False)
    monkeypatch.setattr(issue, "control", lambda *_: parent)
    monkeypatch.setattr(issue, "ISSUE", tmp_path / "issue")
    monkeypatch.setattr(issue, "open_bank", lambda: (None, None))
    return model, joins, parent


def test_no_unsigned_counterjoins_or_changed_population(source):
    model, join, prior = source
    assert issue.binding("tag", None, None)["counterjoin"] == join.RECEIPT_SHA
    join.RECEIPT_SHA = "d" * 64
    with pytest.raises(ValueError, match="incorrect training"):
        issue.binding("tag", None, None)
    model.contract()["counterjoin"] = join.RECEIPT_SHA = ""
    with pytest.raises(ValueError, match="incorrect training"):
        issue.binding("tag", None, None)
    model.contract()["counterjoin"] = join.RECEIPT_SHA = "d" * 64
    prior["rotation"] = "changed"
    with pytest.raises(ValueError, match="different rotation"):
        issue.binding("tag", None, None)
    model.ARMS = issue.NAMES[::-1]
    with pytest.raises(ValueError, match="objective order"):
        issue.arms()


def test_all_and_only_new_rows_sealed(source):
    _, _, prior = source
    experiment = trial.Trial(issue.ISSUE, issue.NAMES, 1024)
    proof = issue.binding("tag", None, None)
    z = torch.arange(33, dtype=torch.float32).reshape(3, 11)
    scope = SimpleNamespace(report=lambda: {})
    with pytest.raises(ValueError, match="score layout"):
        experiment.publish(z.T, dict(binding=proof), scope)
    pin = experiment.publish(z, dict(binding=proof), scope)
    scores, metadata = issue.tape(pin, "tag")
    assert scores.mode == "r" and metadata["shape"] == [3, 11] and tuple(metadata["arms"]) == issue.NAMES
    assert (
        metadata["adaptive_fit"] == issue.ADAPTIVE_FIT and metadata["adaptive_issue"] == issue.ADAPTIVE_ISSUE
    )
    assert metadata["observations"] == "original" and set(metadata["latent"].values()) == {1024}
    np.testing.assert_array_equal(scores, z.numpy())
    del scores
    with pytest.raises(ValueError, match="already issued"):
        experiment.publish(z, dict(binding=proof), scope)
    with pytest.raises(ValueError, match="wrong receipt"):
        issue.tape(pin, "changed")
    prior["owners"] = "changed"
    with pytest.raises(ValueError, match="wrong receipt"):
        issue.tape(pin, "tag")
    prior["owners"] = "axis"
    with (issue.ISSUE / "scores.f32").open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(ValueError, match="score mismatch"):
        issue.tape(pin, "tag")


def test_original_observation_path_and_single_pass(monkeypatch):
    physical = SimpleNamespace(owners=np.arange(3), scan=range(106004))
    bank = SimpleNamespace(owners=physical.owners, bits=range(7))
    layout = SimpleNamespace(order=np.arange(3), scores=np.array([0, 3, 7, 11]))
    monkeypatch.setattr(trial.refit_spectra, "load", lambda: SimpleNamespace(for_fit=lambda _: physical))
    monkeypatch.setattr(trial.kernel, "can_share", lambda m: True)
    monkeypatch.setattr(trial.kernel.stream, "COMPARISONS", 11)
    monkeypatch.setattr(trial.kernel.stream, "Stream", lambda *args: None)

    def encoded(models, x, order, *, adapter, width):
        assert width == 10240 and x is physical and order is layout.order
        assert all(adapter(k, x) is x for k in models)
        return torch.arange(3)

    def sweep(q, models, reader, bounds, windows):
        assert bounds is layout and windows == [(0, 7)]
        assert tuple(models) == issue.NAMES and tuple(map(int, q)) == (0, 1, 2)
        return torch.ones(3, 11), []

    monkeypatch.setattr(trial.kernel, "queries", encoded)
    monkeypatch.setattr(trial.adaptive_issue, "sweep", sweep)
    z, _ = issue.TRIAL.score(dict.fromkeys(issue.NAMES), None, bank, layout, profile=False)
    assert z.shape == (3, 11)
