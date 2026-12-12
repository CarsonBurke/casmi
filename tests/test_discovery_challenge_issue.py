from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.discovery as discovery
from scripts.discovery import challenge_issue as issue


@pytest.fixture
def trial(monkeypatch, tmp_path):
    # Use tiny, signed trial releases and the real binary tape reader.
    code = tmp_path / "train.py"
    code.write_text("new")
    names = issue.NAMES
    recipe = dict(
        base=issue.isomer_fit.contract(), arms=list(names), rotation="fixed", trainer=issue.data.digest(code)
    )
    registry = SimpleNamespace(ARMS=names, DRIVER=code, contract=lambda: recipe)
    monkeypatch.setattr(discovery, "challenge_fit", registry, raising=False)
    control = {
        "rotation": "fixed",
        "shape": [2, 11],
        "contract": "previous",
        "allow_promotion": False,
        "owners": "old owners",
    }
    monkeypatch.setattr(issue, "ROOT", tmp_path)
    monkeypatch.setattr(issue, "ISSUE", tmp_path / "issue")
    monkeypatch.setattr(issue, "open_bank", lambda: (None, None))
    monkeypatch.setattr(issue, "control", lambda *_: control)
    return control, registry


def test_tape_contains_each_fit_separately_and_checks_every_price(trial):
    proof = issue.binding("fit", None, None)
    assert proof["observations"] == "original" and proof["allow_promotion"] is False
    assert proof["rotation_fit"] == issue.ROTATION_FIT and proof["rotation_issue"] == issue.ROTATION_ISSUE
    scores = torch.arange(55, dtype=torch.float32).reshape(5, 11)
    scope = SimpleNamespace(report=lambda: {})
    with pytest.raises(ValueError, match="score layout"):
        issue.write(scores[:4], dict(binding=proof), scope)
    pin = issue.write(scores, dict(binding=proof), scope)
    tape, sealed = issue.tape(pin, "fit")
    assert sealed == proof and tuple(sealed["arms"]) == issue.NAMES
    assert isinstance(tape, np.memmap) and tape.mode == "r"
    np.testing.assert_array_equal(tape, scores.numpy())
    del tape
    with pytest.raises(ValueError, match="untrusted"):
        issue.tape("bad", "fit")
    with pytest.raises(ValueError, match="wrong receipt"):
        issue.tape(pin, "different")
    control, _ = trial
    control["owners"] = "other owners"
    with pytest.raises(ValueError, match="wrong receipt"):
        issue.tape(pin, "fit")
    control["owners"] = "old owners"
    path = issue.ISSUE / "scores.f32"
    assert path.stat().st_size == 55 * 4
    with path.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(ValueError, match="score mismatch"):
        issue.tape(pin, "fit")


def test_other_recipe_and_changed_registry_fail_closed(trial):
    _, trainer = trial
    trainer.ARMS = issue.NAMES[::-1]
    with pytest.raises(ValueError, match="treatment order"):
        issue.arms()
    trainer.ARMS = issue.NAMES
    trainer.contract()["rotation"] = "different"
    with pytest.raises(ValueError, match="candidate draws"):
        issue.binding("fit", None, None)


def test_control_fails_on_changed_axis_without_opening_any_scores(monkeypatch):
    proof = dict(
        arms=["rot_catalogue", "rot_pair"], shape=[2, 88171434], allow_promotion=False, groups="reference"
    )
    monkeypatch.setattr(issue.rotation, "binding", lambda *_: proof)
    monkeypatch.setattr(issue.rotation, "read_receipt", lambda *_: {"binding": dict(proof, groups="other")})
    with pytest.raises(ValueError, match="comparison population"):
        issue.control(None, None)


@pytest.mark.parametrize("missing", [False, True])
def test_every_network_sees_identical_observations_and_empty_scores_fail(monkeypatch, missing):
    owners = np.array([1, 2, 3])
    x = SimpleNamespace(owners=owners, scan=range(106004))
    bank = SimpleNamespace(owners=owners, bits=range(5))
    layout = SimpleNamespace(order=np.arange(3), starts=np.array([1, 0, 2]), ends=np.array([2, 1, 5]))
    monkeypatch.setattr(issue.refit_spectra, "load", lambda: SimpleNamespace(for_fit=lambda _: x))
    monkeypatch.setattr(issue.kernel.stream, "Stream", lambda *args: None)
    monkeypatch.setattr(issue.kernel.stream, "COMPARISONS", 5)
    scores = torch.arange(25, dtype=torch.float32).reshape(5, 5)

    def queries(models, spectra, order, *, adapter):
        assert tuple(models) == issue.NAMES and spectra is x and order is layout.order
        for name in models:
            assert adapter(name, x) is x
        return "encoded"

    def sweep(q, models, reader, layout, windows, n, *, verify):
        assert q == "encoded" and verify and windows == [(0, 5)] and n == 5
        return scores, []

    monkeypatch.setattr(issue.kernel, "queries", queries)
    monkeypatch.setattr(issue.kernel, "sweep", sweep)
    models = dict.fromkeys(issue.NAMES)
    if missing:
        scores[3, 4] = torch.nan
        with pytest.raises(ValueError, match="incomplete"):
            issue.score(models, None, bank, layout, profile=False)
    else:
        prices, _ = issue.score(models, None, bank, layout, profile=False)
        assert prices is scores
        with pytest.raises(ValueError, match="model registry"):
            issue.score(dict.fromkeys(issue.NAMES[::-1]), None, bank, layout, profile=False)
