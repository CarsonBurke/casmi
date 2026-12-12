"""The issuer sees only synthetic, anonymous grids in these tests."""

import json

import numpy as np
import pytest
import torch

from casmi.v35 import choice, nested
from scripts.v35 import hold, nested_train, provenance
from scripts.v35 import nested_issue as issuer


class Teacher(torch.nn.Module):
    def forward(self, x, g, w, valid):
        assert x.dtype == g.dtype == w.dtype == torch.double
        # Deliberately sensitive to averaging hidden copies of an ion's weight.
        return (g[..., 0] + w.sum(1, keepdim=True)).masked_fill(~valid, -torch.inf)


class Outside(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, features, valid):
        return features[..., 4].masked_fill(~valid, -torch.inf).amax(1) + self.shift


def _heads():
    return {name: Outside(i).eval() for i, name in enumerate(nested.ARMS)}


def _fixture(monkeypatch, *, archive_shape=False):
    widths = np.repeat([4, 6], [4500, 1908]) if archive_shape else np.array([6, 2, 4, 8, 10])
    start = np.r_[0, widths.cumsum()]
    peaks = np.arange(len(widths)) % 4
    off = np.r_[0, np.repeat(peaks, widths).cumsum()]
    g = np.zeros((start[-1], 4), dtype="f")
    g[:, 0] = np.arange(len(g))
    obs = np.zeros((off[-1], 16), dtype="f")
    obs[:, 7] = 0.25
    _, slots, arrays = hold.anonymous.inputs({"start": start, "ion_off": off, "global": g, "obs": obs})
    data = {k: v.copy() for k, v in zip(("start", "ion_off", "obs", "global"), arrays, strict=True)}
    # Retain the real canonical inverse and substitute only the authenticated
    # roster and (for small fixtures) the production length check.
    monkeypatch.setattr(hold, "_start", lambda: start)
    if not archive_shape:
        monkeypatch.setattr(hold, "_validate", np.asarray)
    return data, slots, start, g[:, 0].astype(float) + np.repeat(peaks, widths) / 4


def test_student_never_sees_hidden_logits_or_ions(monkeypatch):
    data, slots, start, expected = _fixture(monkeypatch)
    teacher = Teacher().eval()
    out, _ = issuer.predict(data, teacher, _heads(), "cpu")
    visible = np.zeros(len(slots), bool)
    for a, b in zip(data["start"][:-1], data["start"][1:], strict=True):
        visible[slots[a : (a + b) // 2]] = True
    np.testing.assert_array_equal(out["visible"], visible)
    for i, name in enumerate(nested.ARMS):
        np.testing.assert_array_equal(out[name + "_full"], expected)
        np.testing.assert_array_equal(out[name + "_seen"], np.where(visible, expected, -np.inf))
        for a, b in zip(start[:-1], start[1:], strict=True):
            maximum = expected[a:b][visible[a:b]].max()
            np.testing.assert_allclose(out[name + "_outside"][a:b], np.arcsinh(maximum) + i, atol=1e-12)

    hidden = ~visible[slots]
    data["global"][hidden] += 90
    data["obs"][np.repeat(hidden, np.diff(data["ion_off"])), 7] = 1
    after, _ = issuer.predict(data, teacher, _heads(), "cpu")
    for key in out:
        if key.endswith("_full"):
            assert np.any(after[key][visible] != out[key][visible])
        else:
            np.testing.assert_array_equal(after[key], out[key])


def test_real_networks_accept_the_prepared_views(monkeypatch):
    data, *_ = _fixture(monkeypatch)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(35)
        teacher = choice.PeakCompetition("full", width=6).eval().double()
        heads = {a: nested.Outside(a, width=6).eval().double() for a in nested.ARMS}
    out, errors = issuer.predict(data, teacher, heads, "cpu")
    assert out["visible"].sum() * 2 == len(data["global"])
    assert set(errors["visible"]) == {"choice", *nested.ARMS}
    assert max(errors["visible"].values()) <= 1e-11
    assert errors["expansion"]["choice"] <= 1e-11


def test_reversal_rejects_ties_created_or_broken_below_tolerance():
    a, b = np.array([1.0, 1.0]), np.array([1.0, 1.0 + 1e-14])
    for x, y in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="weak order"):
            issuer._verify(x, y, np.array([0, 2]))


def test_invalid_views_and_order_dependent_heads_fail(monkeypatch):
    data, *_ = _fixture(monkeypatch)
    teacher, heads = Teacher().eval(), _heads()
    with pytest.raises(ValueError, match="fields"):
        issuer.predict(dict(data, target=np.zeros(5)), teacher, heads, "cpu")
    with pytest.raises(ValueError, match="arm order"):
        issuer.predict(data, teacher, dict(reversed(heads.items())), "cpu")
    heads["nested"].forward = lambda features, valid: features[:, 0, 4]
    with pytest.raises(ValueError, match="drift"):
        issuer.predict(data, teacher, heads, "cpu")


def test_atomic_signed_issue_and_no_republication(tmp_path, monkeypatch):
    data, _, _, expected = _fixture(monkeypatch, archive_shape=True)
    monkeypatch.setattr(issuer, "ROOT", tmp_path)
    fit = tmp_path / "fit" / "receipt.json"
    fit.parent.mkdir()
    fit.write_text("{}")
    fit_sha = issuer.train.sha(fit)
    run = issuer.predict

    def held(second, *, uniform, grid_sha):
        assert second is False and uniform is True and grid_sha == provenance.HELD
        return data

    def load(sha, device):
        assert sha == fit_sha and device == "cuda"
        return Teacher().eval(), _heads()

    monkeypatch.setattr(hold, "held", held)
    monkeypatch.setattr(nested_train, "load", load)
    monkeypatch.setattr(issuer, "predict", lambda d, t, h, device: run(d, t, h, "cpu"))
    with pytest.raises(ValueError, match="input changed"):
        issuer.issue("0" * 64)
    assert not (tmp_path / "held").exists()
    sha = issuer.issue(fit_sha)
    path = tmp_path / "held" / "receipt.json"
    file = path.with_name("scores.npz")
    r = json.loads(path.read_text())
    assert sha == issuer.train.sha(path)
    assert r["schema"] == "casmi.v35.nested.held.v1" and r["allow_promotion"] is False
    assert r["dependencies"] == issuer.dependencies() and r["issuer"] == issuer.train.sha(issuer.__file__)
    assert r["grid"] == provenance.HELD and r["fit"] == fit_sha and r["shape"] == "first-half"
    assert r["scores"] == issuer.train.sha(file) and tuple(r["arms"]) == nested.ARMS
    with np.load(file, allow_pickle=False) as tape:
        assert tape.files == [
            "visible",
            *(a + s for a in nested.ARMS for s in ("_full", "_seen", "_outside")),
        ]
        assert tape["visible"].dtype == bool and tape["visible"].sum() == 14724
        np.testing.assert_array_equal(tape["hard_full"], expected)
        assert np.isneginf(tape["summary_seen"][~tape["visible"]]).all()
    with pytest.raises(ValueError, match="already issued"):
        issuer.issue(fit_sha)
