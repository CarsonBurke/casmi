from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import regate_innovation as issue


def test_regate_innovation_overlay(monkeypatch):
    monkeypatch.setattr(issue.reader.support, "SIZES", dict(history=1, prospective=1))
    monkeypatch.setattr(issue.reader.support, "WIDTH", 4)

    def orders(offset):
        original = SimpleNamespace(
            sid=np.array([[10, 12, -1, -1]]),
            groups=np.array([[4, 7, -1, -1]]),
            positions=np.array([[10, 12, -1, -1]]) + np.array([[offset, offset, 0, 0]]),
            valid=np.array([[True, True, False, False]]),
        )
        mixed = SimpleNamespace(
            sid=np.array([[25, 10, 12, -1]]),
            groups=np.array([[4, 4, 7, -1]]),
            positions=np.array([[25, 10, 12, -1]]) + np.array([[offset, offset, offset, 0]]),
            valid=np.array([[True, True, True, False]]),
        )
        return {
            k: (dict(products=m, full=m),)
            for k, m in zip(issue.reader.ARMS, (original, mixed, mixed), strict=True)
        }

    slots = {role: orders(i * 80) for i, role in enumerate(issue.ROLES)}
    raw = {
        role: {p: np.array([[[1 + i, 2 + i, 0, 0]]], np.float32) for p in issue.reader.POLICIES}
        for i, role in enumerate(issue.ROLES)
    }

    def index(views, n, offset):
        return (
            np.zeros(2, np.int32),
            np.array([10, 25]),
            np.array([offset]),
            {a: dict(products=np.array([[offset + 1, -2, -3, -1]], np.int32)) for a in ("mixed", "balanced")},
        )

    monkeypatch.setattr(issue.reader.support, "index_role", index)
    samples = dict(
        owner=np.array([0, 0, 1, 1]),
        sid=np.array([10, 25, 10, 25]),
        sentinel=np.array([0, 2]),
        effect=np.array([[1, 6, 2, 8]], np.float32),
    )
    assert issue.check(samples, raw, 1)["history"]["maximum"] == [0.0]
    result = issue.restore(slots, samples, raw, ("like",))
    np.testing.assert_array_equal(result["prospective"]["balanced"]["like"], [[8, 2, 3, 0]])
    samples["sid"][1] = 26
    with pytest.raises(ValueError, match="addresses"):
        issue.restore(slots, samples, raw, ("like",))
    samples["effect"][0, 0] = 1.01
    with pytest.raises(ValueError, match="drift"):
        issue.check(samples, raw, 1)


def test_restored_formula_mass_and_angular_half_compatibility():
    from scripts.discovery import regate_innovation_prices as pricing

    groups = np.array([[4, 4, 4, 3], [6, -1, 6, 7], [-1, -1, -1, -1]])
    m = SimpleNamespace(
        groups=groups,
        valid=groups >= 0,
        native=np.where(groups >= 0, np.arange(12, dtype=np.float32).reshape(3, 4), 0),
        scores=np.where(groups >= 0, groups * 0.91, 0.0),
    )
    d = np.where(m.valid, m.native * (-0.28), 0.0).astype(np.float32)
    frame = pricing.menu(m, np.where(m.valid, groups * 0.18, 0.0))
    physical = {k: d for k in (*issue.MODELS, "like")}
    calibration = {"angular": (0.0, 0.0, 0.0), "half": (0.5, 0.5, 0.0), "scalar": (0.7, 0.3, 0.0)}
    out, proof = pricing.compare(frame, physical, calibration)
    assert all(x["formula_error"] < 1e-10 for x in proof["checks"].values())
    for label, mode in pricing.CONTROLS.items():
        direct = pricing.reference.portable.price(groups, m.native, frame.scores, d, mode)
        np.testing.assert_array_equal(out[label], direct)
    assert np.array_equal(out["half"], out["angular_half"])
    assert not np.array_equal(out["half"], out["angular_within"])
