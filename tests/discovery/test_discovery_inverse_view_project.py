import numpy as np
import pytest
import torch

from scripts.discovery import inverse_view_project as projection


class Encoder:
    mass = torch.zeros(1)

    def __init__(self):
        self.calls = []

    def candidate(self, features):
        self.calls.extend(features.tolist())
        return features


def test_reused_earlier_drawings_and_multiplicity_preserve_every_cell(monkeypatch):
    monkeypatch.setattr(projection, "PAIRS", 2)
    monkeypatch.setattr(projection, "DRAWINGS", 2)
    monkeypatch.setattr(projection, "_encode", lambda net, role: role["query"])
    model = Encoder()
    query = torch.arange(4 * 4 * 8).view(4, 4, 8).float()
    bits = np.array([[32], [255], [6], [17], [5]], np.uint8)
    take = np.array([3, 1, 2, 3, 4, 0, 2, 1], np.int32)
    valid = np.array([[1, 0, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1]], bool)
    expect = np.einsum("qvk,qk->qv", query.numpy()[np.nonzero(valid)[0]], np.unpackbits(bits[take], axis=1))
    native = np.zeros_like(valid, dtype=np.float32)
    native[valid] = expect[:, 0]
    panel = dict(valid=valid, query=query, native=native)
    actual, report = projection.project(model, {"example": panel}, take, bits, profile=1)
    assert report["profile_drawings"] == 2 and report["profile_scores"] == 4
    np.testing.assert_array_equal(actual, expect)
    assert sorted(model.calls) == sorted(np.unpackbits(bits, axis=1).tolist())
    native[0, 0] += 1
    with pytest.raises(ValueError, match="40125"):
        projection.project(model, {"example": panel}, take, bits, profile=1)


def test_signed_prices_recovered_exactly_on_identical_views():
    z = dict(
        valid=np.array([[True], [True]]),
        native=np.array([[0.25], [0.75]], np.float32),
        anchors=np.array([2, 3]),
        peaks=np.array([2, 4]),
        tail_power=np.array([0, 0.5]),
    )
    result = np.array([[0.250001, 0.250001, 0.1, 0.1], [0.75, 0.1, 0.1, 0.1]], np.float32)
    actual = projection.deltas({"role": z}, result)["role"]
    assert actual["delta"][0, 0] == 0
    result[0, 1] = 0.25
    with pytest.raises(ValueError, match="identical"):
        projection.deltas({"role": z}, result)
    with pytest.raises(ValueError, match="unused"):
        projection.plan(np.array([1, 2]), 3, np.array([0, 1]), 1)


def test_price_issuer_checks_prior_slot_and_immutable_binding(tmp_path):
    from types import SimpleNamespace

    from scripts.discovery import inverse_view_issue as issue

    root = tmp_path / "receipt.json"
    pin = issue.support.save(dict(binding={"role": "zero"}), root)
    with pytest.raises(ValueError, match="scope"):
        issue._read(root, pin, {"role": "other"})
    with pytest.raises(ValueError, match="untrusted"):
        issue._read(root, "c" * 64, {"role": "zero"})
    m = SimpleNamespace(
        groups=np.array([[2, 2]]),
        positions=np.array([[0, 3]]),
        sid=np.array([[1, 5]]),
        valid=np.ones((1, 2), bool),
        scores=np.array([[0.2, 0.1]]),
        native=np.array([[0.3, 0.8]]),
    )
    release = dict(slots=issue.support.control.support(m), queries=1, prices=2)
    parts = dict(
        anchors=np.array([1]), peaks=np.array([1]), tail_power=np.array([0.0]), delta=np.zeros((3, 2))
    )
    z = issue._role(m, m.scores, m.native, release, parts)
    assert np.array_equal(z[1]["half"], z[1]["anchor"])
    m.sid[0, 0] += 1
    with pytest.raises(ValueError, match="positions"):
        issue._role(m, m.scores, m.native, release, parts)
