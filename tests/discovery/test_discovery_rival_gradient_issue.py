"""Signed controls, role equality and tensor checks for the two new estimators."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.discovery as discovery
from casmi.inverse import capacity
from scripts.discovery import rival_gradient_issue as trial


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    driver = tmp_path / "trainer"
    driver.write_text("projected")
    fixed = dict.fromkeys(trial.FIXED, "source")
    old = dict(arms=["uniform", "leaders"], bank="source", shape=[4, 9], contract="prior", issuer="signed")
    new = dict(
        fixed,
        arms=list(trial.NAMES),
        trainer=trial.data.digest(driver),
        schema="casmi.rival-gradient.training.v1",
        correction="leaders-minus-uniform",
        peers="all-live-composition-batch",
    )
    trainer = SimpleNamespace(ARMS=trial.NAMES, ROOT=trial.ROOT, DRIVER=driver, contract=lambda: new)
    monkeypatch.setattr(discovery, "rival_gradient_fit", trainer, raising=False)
    monkeypatch.setattr(trial, "previous_fit", lambda: dict(contract=fixed))
    monkeypatch.setattr(trial, "read_receipt", lambda *args: dict(binding=old))
    monkeypatch.setattr(trial.control, "binding", lambda *args: old)
    monkeypatch.setattr(trial.kernel, "open_bank", lambda: (None, None))
    monkeypatch.setattr(trial, "ISSUE", tmp_path / "issue")
    return trainer, old


def test_control_binding_and_change_detection(recipe):
    trainer, old = recipe
    proof = trial.binding("a" * 64, None, None)
    assert proof["shape"] == [2, 9] and proof["control_tape"] == trial.TAPE
    assert proof["control_fit"] == trial.FIT and proof["arms"] == ["centered", "query"]
    for name in (*trial.FIXED, "arms", "trainer", "schema", "correction", "peers"):
        previous = trainer.contract()[name]
        trainer.contract()[name] = "changed"
        with pytest.raises(ValueError, match="training role"):
            trial.recipe(trainer)
        trainer.contract()[name] = previous
    with pytest.raises(ValueError, match="trained controls"):
        trial.binding(trial.FIT, None, None)
    old["arms"].reverse()
    with pytest.raises(ValueError, match="trained controls"):
        trial.binding("a" * 64, None, None)


def test_schedule_requires_identical_physical_comparisons():
    old = dict(
        schedule=dict(rows="a", prior="b", turn="c", local="d", read_s=3),
        teacher=[0],
        binding={},
        weights="old",
    )
    new = dict(old, schedule=dict(old["schedule"], additional=4500, read_s=20), weights="new")
    for k in trial.NAMES:
        new[k] = dict(parameters=99_640_320, steps=1680)
    trial.matched_schedule(new, old)
    for name in ("rows", "prior", "turn", "local"):
        with pytest.raises(ValueError, match="schedule"):
            trial.matched_schedule(dict(new, schedule=dict(new["schedule"], **{name: "x"})), old)
    for invalid in (
        dict(new, teacher=[0, 2]),
        dict(new, weights="old"),
        dict(new, binding={"rows": "wrong"}),
        dict(new, centered=dict(parameters=99_640_320, steps=1679)),
    ):
        with pytest.raises(ValueError, match="schedule"):
            trial.matched_schedule(invalid, old)


def test_meta_shapes_and_order():
    with torch.device("meta"):
        models = {k: capacity.make("structure", 65536) for k in trial.NAMES}
        trial.validate_models(models)
        with pytest.raises(ValueError, match="Structure"):
            trial.validate_models(dict(reversed(models.items())))
        with pytest.raises(ValueError, match="Structure"):
            trial.validate_models(dict(models, query=capacity.make("wide", 65536)))


def test_prior_must_match_both_states(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    weights = {k: dict(prior=torch.ones(11)) for k in trial.NAMES}
    prior = trial.data.sha(weights["query"]["prior"].numpy())
    monkeypatch.setattr(trial, "checkpoint", lambda *args: (path, None, prior))
    torch.save(weights, path)
    assert tuple(trial.inspect_weights(None, None, None)[2]) == trial.NAMES
    weights["query"]["prior"][7] = 0
    torch.save(weights, path)
    with pytest.raises(ValueError, match="prior"):
        trial.inspect_weights(None, None, None)


def test_signed_price_payload_control_and_checksum(recipe):
    _, old = recipe
    fit = "d" * 64
    target = trial.catalogue_trial.Trial(trial.ISSUE, trial.NAMES, 1024)
    scores = torch.arange(18, dtype=torch.float32).reshape(2, 9)
    proof = trial.binding(fit, None, None)
    pin = target.publish(scores, dict(binding=proof), SimpleNamespace(report=lambda: {}))
    np.testing.assert_array_equal(trial.tape(pin, fit)[0], scores)
    old["issuer"] = "substitution"
    with pytest.raises(ValueError, match="receipt"):
        trial.tape(pin, fit)
    old["issuer"] = "signed"
    with (trial.ISSUE / "scores.f32").open("r+b") as raw:
        raw.write(b"x")
    with pytest.raises(ValueError, match="score mismatch"):
        trial.tape(pin, fit)
