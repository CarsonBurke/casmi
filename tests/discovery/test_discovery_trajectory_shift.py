"""Controlled support, pricing and horizon-transfer fixtures."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import trajectory_shift_prices as price
from scripts.discovery import trajectory_shift_probe_grade as probe


def slate():
    sid = np.array([[7, 6, 5, 2, -1], [8, 4, 1, 3, -1], [9, 10, 11, -1, -1]])
    s = np.array([[0.6, 0.45, 0.5, 0.9, 0], [0.9, 0.6, 0.1, 0.2, 0], [0.7, 0.2, 0.8, 0, 0]], float)
    groups = np.array([[1, 1, 1, 2, -1], [1, 1, 1, 1, -1], [2, 2, 2, -1, -1]])
    support = np.array([[3, 3, 3, 5, -1], [1, 1, 2, 3, -1], [0, 0, 0, -1, -1]])
    return SimpleNamespace(sid=sid, valid=sid >= 0, scores=s, weighted=s * 0.3, groups=groups), support


def test_control_price():
    m, _ = slate()
    cfg = {
        k: dict(calibration=x) for k, x in zip(("six", "twelve"), ((0.4, 0.6, 0), (0.2, 0.5, 0)), strict=True)
    }
    c = price.calibration(cfg, (0.3, 0.1, 0))
    assert c["six"] == c["six_erase"] and c["twelve"] == c["twelve_near"] == c["twelve_reverse"]
    effects = np.broadcast_to(m.scores, (len(price.issue.ARMS), 3, 5)).astype(np.float32)
    outputs, checks = price.decide(m, effects, c)
    assert len(outputs) == len(price.issue.ARMS) == len(checks)
    for arm, (a, b, _) in c.items():
        plain = m.scores + effects[0]
        expected = plain - a * m.weighted
        score = outputs[arm]
        assert score[0, 0] - score[0, 1] == pytest.approx(expected[0, 0] - expected[0, 1])
        assert score[0, 3] == plain[0, 3] - b * m.weighted[0, 3]
        assert not score[~m.valid].any()
    effects[0, 0, -1] = 1.0
    with pytest.raises(ValueError, match="physical"):
        price.decide(m, effects, c)


def test_new_same_support_and_frozen_pair():
    m, s = slate()
    t = np.array([0, 2, 5])
    yes = np.ones(3, bool)
    mask = probe.questions(m, t, s, np.array([5, 11]), yes, yes)
    assert np.array_equal(mask["same"][0], [False, True, True, False, False])
    assert np.array_equal(mask["same_clear_new_both"][0], [False, True, False, False, False])
    assert not mask["same"][1:].any() and not mask["formula"][2].any()
    z = m.scores.copy()
    z[0, 1] = 100.0
    scores = {"scalar": m.scores, "new": z}
    r = probe.grade(m, scores, mask, t, np.arange(3), pairs=(("new", "scalar"),), draws=32)
    assert r["group"]["same"]["scores"]["new"]["nll"] > 99
    assert r["group"]["same_clear_new_both"]["pairs"] == 1
    assert r["leaders"]["same"]["scores"]["new"]["nll"] == pytest.approx(np.logaddexp(0, -0.1))
    assert r["leaders"]["same_clear_new_both"] == dict(n=0)
    assert r["leaders"]["formula"]["n"] == 1
    assert r["group"]["formula"]["n"] == 2
    with pytest.raises(ValueError, match="exposure"):
        probe.questions(m, t, s, np.array([6, 5]), yes, yes)
