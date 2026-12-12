"""No hidden scoring input, swapped ancestor or altered observation axis in the catalogue issue."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.discovery as discovery
from casmi.inverse import capacity
from scripts.discovery import crossfit_mass_issue as issue


def test_structure_preserves_query_and_learned_dimensions():
    with torch.device("meta"):
        models = {name: capacity.make("structure", 65536) for name in issue.NAMES}
        issue.validate_models(models)
        for policy, width in [("adaptive", 69632), ("wide", 65536)]:
            models["uncertainty"] = capacity.make(policy, width)
            with pytest.raises(ValueError, match="projection"):
                issue.validate_models(models)


def test_complete_finite_toy_states_only():
    def model(_):
        return torch.nn.Linear(3, 1)

    # The fixture checks state restoration only and executes no CPU inference.
    states = {name: model(name).state_dict() for name in issue.NAMES}
    restored = issue.kernel.restore(states, issue.NAMES, model, "cpu")
    assert all(not m.training and not m.weight.requires_grad for m in restored.values())
    for invalid in (dict(reversed(states.items())), dict(states, auxiliary={})):
        with pytest.raises(ValueError, match="registry"):
            issue.kernel.restore(invalid, issue.NAMES, model, "cpu")
    with pytest.raises(ValueError, match="tensors"):
        issue.kernel.restore(dict(states, leaders={}), issue.NAMES, model, "cpu")
    states["leaders"]["weight"][0, 1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        issue.kernel.restore(states, issue.NAMES, model, "cpu")


def test_cannot_swap_omit_or_inject_ancestry(monkeypatch):
    spec = dict(bank=issue.release.SUPPORT)
    monkeypatch.setattr(issue.fit_structure, "_plan", lambda: object())
    monkeypatch.setattr(issue.fit_structure, "_contract", lambda _: spec)
    doc = dict(contract=spec, profile=False, fits=[dict(parent=i) for i in range(2)])
    monkeypatch.setattr(issue, "read_receipt", lambda *_: doc)
    a, b = [SimpleNamespace(reference=lambda i=i: i) for i in range(2)]
    issue._parents(dict(parents=dict(route0=a, route1=b)))
    for forged in (dict(route0=b, route1=a), dict(route0=a), dict(route0=a, route1=b, other=b)):
        with pytest.raises(ValueError, match="substituted"):
            issue._parents(dict(parents=forged))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    raw = issue.isomer_fit.contract()
    driver = tmp_path / "trainer.py"
    driver.write_text("fixture")
    cfg = dict(
        base={k: raw[k] for k in ("projection", "refit", "model", "recipe")},
        trainer=issue.data.digest(driver),
        arms=list(issue.NAMES),
        bank=issue.BANK,
    )
    trainer = SimpleNamespace(contract=lambda: cfg, ARMS=issue.NAMES, ROOT=issue.ROOT, DRIVER=driver)
    previous = {k: k for k in issue.AXES} | dict(contract="prior", shape=[5, 13])
    monkeypatch.setattr(discovery, "crossfit_mass_fit", trainer, raising=False)
    monkeypatch.setattr(issue.join_issue, "control", lambda *_: previous)
    monkeypatch.setattr(issue.kernel, "open_bank", lambda: (None, None))
    monkeypatch.setattr(issue, "ISSUE", tmp_path / "issue")
    return trainer, previous


def test_wrong_support_epoch_order_or_driver_cannot_issue(trial):
    trainer, _ = trial
    current = trainer.contract()
    for k, bad in (
        ("base", {}),
        ("bank", issue.release.SUPPORT),
        ("arms", list(reversed(issue.NAMES))),
        ("trainer", "other"),
    ):
        old = current[k]
        current[k] = bad
        with pytest.raises(ValueError, match="changed training"):
            issue.recipe(trainer)
        current[k] = old


def test_sealed_order_support_axes_and_exact_payload(trial):
    trainer, previous = trial
    path = issue.ISSUE
    target = issue.catalogue_trial.Trial(path, issue.NAMES, 1024)
    fit = "a" * 64
    proof = issue.binding(fit, None, None)
    assert proof["shape"] == [4, 13]
    assert proof["bank"] == trainer.contract()["bank"]
    assert "rotation" not in proof and "support" not in proof
    values = torch.arange(52, dtype=torch.float32).reshape(4, 13)
    scope = SimpleNamespace(report=lambda: {})
    digest = target.publish(values, dict(binding=proof), scope)
    np.testing.assert_array_equal(issue.tape(digest, fit)[0], values)
    for obj, k in ((previous, "owners"), (trainer.contract(), "bank")):
        old = obj[k]
        obj[k] = "e" * 64
        with pytest.raises(ValueError, match="wrong receipt|changed training"):
            issue.tape(digest, fit)
        obj[k] = old
    with pytest.raises(ValueError, match="already issued"):
        target.publish(values, dict(binding=proof), scope)
    with (path / "scores.f32").open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"x")
    with pytest.raises(ValueError, match="score mismatch"):
        issue.tape(digest, fit)
