from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import prospective_probes_grade as audit


def test_slope_matches_finite_difference_and_excludes_padding():
    x = np.array([[3.0, 4.0, 1.0], [0.0, 0.0, 0.0]])
    y = np.array([[0.5, -0.5, 10.0], [-1.0, 1.0, 0.0]])
    ok = np.array([[True, True, False], [True, True, True]])
    tar = np.array([1, 1])
    family = np.arange(2)

    def z(t):
        a = np.where(ok, x + t * y, -np.inf)
        return (a[:, 1] - np.logaddexp.reduce(a, axis=1)).mean()

    r = audit.slope(x, y, ok, tar, family)
    assert np.isclose(r["derivative"]["mean"], (z(1e-5) - z(-1e-5)) / 2e-5)
    assert np.isclose(r["log_improvement"]["mean"], z(1) - z(0))
    assert r["derivative"]["families"] == 2
    with pytest.raises(ValueError, match="invalid conditional"):
        audit.slope(x, y, ~ok, tar, family)


def test_competing_class_and_live_target_presence():
    m = SimpleNamespace(
        sid=np.array([[7, 8, 9], [1, 2, -1], [5, -1, -1]]),
        groups=np.array([[4, 4, 5], [7, 7, -1], [1, -1, -1]]),
    )
    tar = np.array([0, 0, 3])
    cls = np.array([[1, 1, 2], [1, 2, -1], [0, -1, -1]])
    base = np.array([[0.4, 0.7, 2.0], [1.0, 0.6, 0.0], [1.0, 0.0, 0.0]])
    y = np.zeros((len(audit.issue.ARMS), *base.shape))
    y[:, 0, 0] = 0.5
    y[:, 1, 0] = -0.7
    out = audit.conditional(m, tar, np.arange(3), cls, base, y)["paired"]
    assert out["tied"]["all"]["movement"]["n"] == 1
    assert out["tied"]["losses"]["rescued"] == 1
    assert out["isomer"]["all"]["regressed"] == 1
    assert out["rival"]["all"]["rescued"] == 0
    assert out["overall"]["derivative"]["n"] == 2


def test_grade_blocks_without_both_authorizations():
    with pytest.raises(ValueError, match="both authorized"):
        audit.issue.read({"history": "missing"}, "history")
    with pytest.raises(ValueError, match="no other"):
        audit.run("test")
