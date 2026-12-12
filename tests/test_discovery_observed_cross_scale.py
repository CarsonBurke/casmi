import numpy as np
import pytest
from scipy.special import softmax

from scripts.discovery import observed_cross_scale as trial


def geometry():
    base = np.array([[12, 9, 0, -0.5, 0], [1, 1.1, 2, 0, 0], [0] * 5], float)
    groups = np.array([[5, 6, 6, 5, -1], [5, 8, 5, -1, -1], [-1] * 5])
    before = np.array([[9, 0.1, 1.0, 34, 0], [5, -2, -1, 0, 0], [0] * 5])
    return trial.Geometry(groups, base), base, groups, before


def test_pure_temperature_and_offsets():
    g, base, group, before = geometry()
    after = before * 0.5 + np.array([213.1, -301.1, 0])[:, None] * (group >= 0)
    values, stats = trial.scale(g, base + before, base + after)
    assert stats["whole"]["ratio"] == pytest.approx(0.5)
    for k in ("half", "population", "owner"):
        np.testing.assert_allclose(values[k], values["anchor"], rtol=0, atol=1e-11)
    assert all(not x[group < 0].any() for x in values.values())


def test_exact_joint_decomposition():
    g, base, groups, before = geometry()
    old = base + before
    within, formula = g.response(old)
    total = g.owner.total(old[g.cells])
    after = g.compose(0.3 * formula, 4.0 * within, total)
    values, stats = trial.scale(g, old, after)
    assert stats["formula"]["ratio"] == pytest.approx(0.3)
    assert stats["conditional"]["ratio"] == pytest.approx(4.0)
    for k in ("pooled", "local", "anchor"):
        np.testing.assert_allclose(values[k], after, rtol=0, atol=1e-11)
    np.testing.assert_allclose(values["direction"], old, rtol=0, atol=1e-11)
    for i in (0, 1):
        live = groups[i] >= 0
        for tag in np.unique(groups[i, live]):
            take = groups[i] == tag
            np.testing.assert_allclose(softmax(values["formula"][i, take]), softmax(old[i, take]))
            expected = np.exp(old[i, take]).sum() / np.exp(old[i, live]).sum()
            actual = np.exp(values["within"][i, take]).sum() / np.exp(values["within"][i, live]).sum()
            assert actual == pytest.approx(expected)


def test_direction_reversal_and_missing_variation():
    s = trial.Segments.make(np.array([0, 2, 4, 6, 8]), 9)
    old = np.array([1, -2, 0, 0, 3, 4, 1, 1, 100], float)
    target = np.array([-2, 1, 2, 5, 0, 0, 5, 5, 20], float)
    arms, stats = trial.transform(s, old, target)
    np.testing.assert_allclose(arms["direction"], [-1.5, 1.5, -1.5, 1.5, -0.5, 0.5, 0, 0, 0])
    np.testing.assert_allclose(arms["local"], [1.5, -1.5, 0, 0, 0, 0, 0, 0, 0])
    assert stats["opposite"] == stats["emerged"] == stats["vanished"] == 1


def test_support_and_pair_guards():
    g, base, groups, _ = geometry()
    with pytest.raises(ValueError, match="invalid physical"):
        trial.Geometry(groups, base + 1)
    values, _ = trial.scale(g, base, base)
    for v in values.values():
        np.testing.assert_allclose(v, base, atol=1e-12)
    assert len(trial.pairs()) == 54
