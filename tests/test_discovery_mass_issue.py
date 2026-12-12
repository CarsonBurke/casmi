"""An adaptive fragment grid cannot silently change a scan, another channel or a training arm."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.discovery as discovery
from casmi.inverse import capacity
from scripts.discovery import mass_issue as issue


def _physical(pin, first, second):
    def pack(x, dtype):
        return np.array(x, dtype=dtype).tobytes()

    return issue.refit_spectra.Spectra(
        pack([4, 17], "<u4"),
        pack([0, 1, 3], "<i8"),
        pack([7, 8, 13], "<u4"),
        pack([0, 2, 4], "<i8"),
        pack([first, 32768, second, 65535], "<i4"),
        pack([0.6, 0.8, 0.8, 0.6], "<f4"),
        pin,
    )


@pytest.fixture
def source(monkeypatch, tmp_path):
    path = tmp_path / "fit.py"
    path.write_text("mass trainer fixture")
    original = _physical(issue.refit_spectra.RECEIPT_SHA, 3, 8)
    revised = _physical("b" * 64, 5, 11)
    inputs = SimpleNamespace(
        FIT="a" * 64, RECEIVER=revised.sha256, __file__=path, load_receiver=lambda: revised
    )
    grid = SimpleNamespace(PIN="c" * 64, __file__=path)
    cfg = dict(
        base=issue.isomer_fit.contract(),
        arms=list(issue.NAMES),
        rotation="rotation",
        trainer=issue.data.digest(path),
        projections=issue.PROJECTIONS.copy(),
        anchor_weight=64 * (1 - 2048 / 9216),
        mass_fit=inputs.FIT,
        mass_receiver=inputs.RECEIVER,
        grid=grid.PIN,
    )
    parent = dict(
        rotation="rotation", shape=[5, 11], contract="control", owners="axis", allow_promotion=False
    )
    fit = SimpleNamespace(ARMS=issue.NAMES, contract=lambda: cfg, DRIVER=path)
    monkeypatch.setattr(discovery, "mass_fit", fit, raising=False)
    monkeypatch.setattr(discovery, "mass_grid", grid, raising=False)
    monkeypatch.setattr(discovery, "mass_spectra", inputs, raising=False)
    monkeypatch.setattr(issue.join_issue, "control", lambda *_: parent)
    monkeypatch.setattr(issue, "ISSUE", tmp_path / "issue")
    monkeypatch.setattr(issue, "open_bank", lambda: (None, None))
    return original, revised, inputs, cfg


def test_projections_use_verified_physical_data_and_permutation(source):
    original, revised, _, _ = source
    calls = []

    class Model:
        def spectrum(self, idx, weight, *, kernel):
            assert kernel == "dense"
            calls.append((idx.clone(), weight.clone()))
            return idx[:, :1].float().expand(-1, 10240), None

    models = {name: Model() for name in issue.NAMES}
    q = issue.encode(models, original, np.array([1, 0]), device="cpu")
    assert q.shape == (3, 2, 10240)
    assert q[:, :, 0].tolist() == [[11, 5], [8, 3], [11, 5]]
    for (idx, weight), x in zip(calls, [revised, original, revised], strict=True):
        np.testing.assert_array_equal(idx.numpy(), x.indices.reshape(2, 2)[::-1])
        np.testing.assert_array_equal(weight.numpy(), x.values.reshape(2, 2)[::-1])


@pytest.mark.parametrize("column", ["owners", "owner_offsets", "scan", "indices", "values"])
def test_wrong_population_or_collateral_feature_change(source, column):
    original, revised, inputs, _ = source
    raw = getattr(revised, column).copy()
    raw[1] -= 1
    inputs.load_receiver = lambda: replace(revised, **{"_" + column: raw.tobytes()})
    with pytest.raises(ValueError, match="owner|outside fine"):
        issue.receiver(original)


def test_variable_support_requires_same_channel_power_and_other_features(source):
    original, revised, inputs, _ = source
    expanded = replace(
        revised,
        _indptr=np.array([0, 3, 5], "<i8").tobytes(),
        _indices=np.array([4, 5, 32768, 11, 65535], "<i4").tobytes(),
        _values=np.array([0.36, 0.48, 0.8, 0.8, 0.6], "<f4").tobytes(),
    )
    inputs.load_receiver = lambda: expanded
    assert issue.receiver(original).spectra is expanded
    values = expanded.values.copy()
    values[1] *= 1.01
    inputs.load_receiver = lambda: replace(expanded, _values=values.tobytes())
    with pytest.raises(ValueError, match="channel power"):
        issue.receiver(original)


def test_unchanged_receiver_and_forged_identity_fail(source):
    original, revised, inputs, _ = source
    inputs.load_receiver = lambda: replace(original, sha256=revised.sha256)
    with pytest.raises(ValueError, match="wrong mass receiver"):
        issue.receiver(original)
    inputs.load_receiver = lambda: replace(revised, sha256=inputs.FIT)
    with pytest.raises(ValueError, match="wrong mass receiver"):
        issue.receiver(original)


@pytest.mark.parametrize("field", ["mass_fit", "mass_receiver", "grid", "anchor_weight", "projections"])
def test_refuse_changed_recipe(source, field):
    *_, cfg = source
    cfg[field] = 0
    with pytest.raises(ValueError, match="changed projection"):
        issue.binding("fit", None, None)


def test_frozen_width_and_order():
    with torch.device("meta"):
        models = {name: capacity.make("structure", 65536) for name in issue.NAMES}
        issue.validate_models(models)
        with pytest.raises(ValueError, match="registry"):
            issue.validate_models(dict(reversed(models.items())))
        models["mass"] = capacity.make("adaptive", 69632)
        with pytest.raises(ValueError, match="Structure projection"):
            issue.validate_models(models)


def test_published_rows_are_signed_against_both_releases(source):
    _, _, inputs, cfg = source
    trial = issue.MassTrial(issue.ISSUE, issue.NAMES, 1024)
    proof = issue.binding("fit", None, None)
    expected = torch.arange(33, dtype=torch.float32).reshape(3, 11)
    pin = trial.publish(expected, {"binding": proof}, SimpleNamespace(report=lambda: {}))
    prices, receipt = issue.tape(pin, "fit")
    assert receipt["adaptive_fit"] == issue.ADAPTIVE_FIT
    assert receipt["adaptive_issue"] == issue.ADAPTIVE_ISSUE
    assert receipt["mass_fit"] == inputs.FIT and receipt["mass_receiver"] == inputs.RECEIVER
    assert receipt["anchor_weight"] == 64 * (1 - 2048 / 9216)
    np.testing.assert_array_equal(prices, expected.numpy())
    cfg["mass_fit"] = inputs.FIT = "d" * 64
    with pytest.raises(ValueError, match="wrong receipt"):
        issue.tape(pin, "fit")
