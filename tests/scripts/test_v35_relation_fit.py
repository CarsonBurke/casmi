"""CPU-only checks of the matched fit and the signed all-arm checkpoint boundary."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.v35 import relational
from scripts.v35 import relation_fit as fit
from scripts.v35 import train


def fixture():
    rng = np.random.default_rng(37)
    widths = np.array([2, 4, 2, 6, 2])
    peaks = np.array([3, 3, 0, 1, 2])
    start = np.r_[0, widths.cumsum()]
    off = np.r_[0, np.repeat(peaks, widths).cumsum()]
    g = rng.standard_normal((start[-1], 4), dtype=np.float32)
    obs = rng.random((off[-1], 16), dtype=np.float32)
    obs[:, 0] = 1
    obs[:, 6] = 0
    obs[:, 14:] = np.repeat(g[:, 1::-1], np.diff(off), axis=0)
    for i, n in enumerate(peaks):
        obs[off[start[i]] : off[start[i + 1]], 7] = np.tile(rng.random(n), widths[i])
    return {
        "start": start,
        "ion_off": off,
        "obs": obs,
        "global": g,
        "target": np.array([1, 0, 0, 5, 0]),
    }


def test_match_initial_parameters_without_sharing_storage(monkeypatch):
    rng = torch.random.get_rng_state()
    models, digest = fit.initialize()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert tuple(models) == relational.ARMS
    assert all(fit._initial_digest(m) == digest for m in models.values())
    for parameters in zip(*(m.parameters() for m in models.values()), strict=True):
        assert len({p.data_ptr() for p in parameters}) == len(models)
        assert all(torch.equal(p, parameters[0]) for p in parameters)
    original = relational.Relation

    def different(arm):
        m = original(arm)
        if arm == "paired":
            with torch.no_grad():
                next(m.parameters()).add_(1)
        return m

    monkeypatch.setattr(relational, "Relation", different)
    with pytest.raises(ValueError, match="initial"):
        fit.initialize()


def test_fit_matches_signed_optimizer_on_unequal_scan_counts(monkeypatch):
    batches = train.prepare(fixture(), "cpu", training=True)
    assert sorted(len(b.target) for b in batches) == [1, 1, 3]
    models, _ = fit.initialize()
    # Keep the original optimizer, loss and schedule intact. Substitute only the model under test.
    monkeypatch.setattr(train, "choice", SimpleNamespace(PeakCompetition=relational.Relation))
    with torch.random.fork_rng(devices=[]):
        expected, trace = train.fit_arm(batches, "paired", "cpu", epochs=2)
        actual, losses = fit.fit_arm(batches, models["paired"], "cpu", epochs=2)
    assert losses == trace
    for a, b in zip(actual.parameters(), expected.parameters(), strict=True):
        assert torch.equal(a, b)


def test_recycled_final_pass_has_parameter_gradients_under_autocast():
    # A detached first pass must not leave detached cached weights in the final pass.
    model = fit.initialize()[0]["recycled"]
    b = train.prepare(fixture(), "cpu", training=True)[0]
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits = model(*b.inputs())
        loss = torch.nn.functional.cross_entropy(logits, b.target, reduction="sum")
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_grid_pin_checked_before_read(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.choices, "fit", lambda **kw: pytest.fail("unexpected training read"))
    with pytest.raises(ValueError, match="uniform"):
        fit.run(tmp_path, "0" * 64, "cpu")


def test_three_arm_cpu_round_trip_and_provenance_checks(tmp_path, monkeypatch):
    data = fixture()
    calls = []

    def read(**kwargs):
        calls.append(kwargs)
        return data

    monkeypatch.setattr(fit.choices, "fit", read)
    monkeypatch.setattr(fit, "OUTPUT", tmp_path)
    monkeypatch.setattr(fit, "SIZE", dict(scans=5, slots=16, ions=len(data["obs"])))
    meta = fit.run(tmp_path, fit.GRID_SHA, "cpu")
    assert calls == [dict(uniform=True, grid_sha=fit.provenance.FIT)]
    assert meta["epochs"] == 10 and meta["batches"] == 3
    assert meta["uniform"] is True and meta["role"] == "fit" and meta["allow_promotion"] is False
    assert {"relation_fit.py", "relational.py", "choices.py", "train.py", "provenance.py"} <= set(
        meta["sources"]
    )
    receipt = tmp_path / "receipt.json"
    weights = tmp_path / "weights.pt"

    def restore(report):
        receipt.write_text(json.dumps(report, allow_nan=False))
        return fit.load(train.sha(receipt), "cpu")

    models = restore(meta)
    assert tuple(models) == relational.ARMS
    state = torch.load(weights, map_location="cpu", weights_only=True)
    for arm, model in models.items():
        stats = meta["stats"][arm]
        assert stats["parameters"] == sum(p.numel() for p in model.parameters())
        assert len(stats["loss"]) == 10 and np.isfinite(stats["loss"]).all()
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        for k, v in model.state_dict().items():
            assert v.dtype == torch.float64 and torch.equal(v, state[arm][k].double())
    with pytest.raises(ValueError, match="receipt"):
        fit.load("0" * 64, "cpu")
    for changed in (dict(scans=4), dict(role="held"), dict(sources={}), dict(allow_promotion=True)):
        with pytest.raises(ValueError, match="contract"):
            restore(meta | changed)
    torch.save(dict(reversed(state.items())), weights)
    with pytest.raises(ValueError, match="weights"):
        restore(meta)
    with pytest.raises(ValueError, match="roster"):
        restore(meta | dict(weights=train.sha(weights)))
    next(iter(state["paired"].values())).fill_(float("nan"))
    torch.save(state, weights)
    with pytest.raises(ValueError, match="parameter"):
        restore(meta | dict(weights=train.sha(weights)))
