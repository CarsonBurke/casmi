import numpy as np
import pytest

from scripts.v34 import slate_unary as unary
from scripts.v34 import slate_unary_fit as fit


def evidence():
    g = np.array([[5, 1, 2, 3], [4, 3, 1, 0], [2, 1, 1, 1]], np.float32)
    off = np.array([0, 2, 4, 4])
    a = np.zeros((4, 16), np.float32)
    a[:, 14:] = np.repeat(g[:, 1::-1], np.diff(off), axis=0)
    a[:, 0] = [1, 0, 1, 1]
    a[:, 1] = [1, 0.5, 0.7, 0.4]
    a[:, 4] = [0.25, 1, 0.3, 0]
    a[:, 6] = a[:, 4] == 0
    a[:, 7] = [1, 1, 1, 1]
    a[:, 9] = [2, 99, 1.5, 90]
    return a, g, off


def test_structure_only_support_and_shrinkage():
    a, g, off = evidence()
    z = unary.features(a, g, off)
    assert z.shape == (3, 52)
    np.testing.assert_array_equal(z[:, :4], g)
    assert not z[-1, 4:].any()
    np.testing.assert_allclose(z[0, -2:], 1 / np.sqrt(2))
    np.testing.assert_allclose(z[0, 4 + 26], 2 / np.sqrt(2))
    np.testing.assert_allclose(z[0, 4 + 26 + 12], (2 - 2 / 1.25) / np.sqrt(2))
    a[1::2, 9] = -2
    np.testing.assert_array_equal(z, unary.features(a, g, off))


def test_zero_measurement_or_all_empty_retain_globals():
    a, g, off = evidence()
    a[:, 7] = 0.0
    z = unary.features(a, g, off)
    assert not z[:, 4:].any()
    np.testing.assert_array_equal(z, unary.features(a[:0], g, off * 0))


def test_independent_scores_equal_training_contrast():
    a, g, off = evidence()
    basis = np.linspace(-2, 3, 52)
    pair_obs = np.stack([a[:2], a[2:]], axis=1)
    paired = unary.differences(pair_obs, g[None, :2], off[:2], np.array([0]))
    rev = unary.differences(pair_obs[:, ::-1], g[None, 1::-1], off[:2], np.array([0]))
    np.testing.assert_array_equal(paired, -rev)
    s = unary.score(a, g, off, np.arange(3), basis)
    np.testing.assert_allclose(paired @ basis, s[0] - s[1], atol=1e-12)
    np.testing.assert_allclose(unary.score(a, g, off, np.array([1]), basis), [s[1]], atol=1e-12)
    full = unary.centered(s, np.repeat(3, 3))
    reduced = unary.centered(s[:2], np.repeat(3, 2))
    assert full[0] - full[1] == pytest.approx(reduced[0] - reduced[1])
    assert sum(full) == pytest.approx(0, abs=1e-12)


def test_wrong_scan_and_nontraining_labels_fail():
    a, g, off = evidence()
    with pytest.raises(ValueError, match="mixed"):
        unary.features(a[::-1], g, off)
    with pytest.raises(ValueError, match="training"):
        fit.train(np.ones((8, 52)), np.arange(4), np.zeros(4, bool))


def test_offset_and_rms_are_applied_without_edge_clipping(monkeypatch):
    x = np.zeros((100, 52))
    x[:, 0] = 2
    x[0, 1] = 400

    def solve(arm, raw, columns, weights):
        assert arm == "balance"
        np.testing.assert_array_equal(raw, x[:, 0])
        assert columns[0, 1] == 10
        return {"beta": np.ones(52)}

    monkeypatch.setattr(fit.rb, "fit_arm", solve)
    vector = fit.head(x, np.ones(50))
    assert vector[:2].tolist() == [1.5, 0.025]


def test_domain_update_only_touches_changed_scan(monkeypatch):
    from scripts.v34 import slate_unary_issue as issue

    a, g, off = evidence()
    d = dict(scan_ids=np.array([0, 0, 1]), off=off, slot_off=np.arange(4), slot_instance=np.arange(3))
    weights = np.arange(1, unary.WIDTH + 1, dtype=float)
    tape = {"obs": a, "global": g}
    initial, original = issue.project(d, tape, weights)
    a[0, 3] = 1.0
    expected, _ = issue.project(d, tape, weights)
    update = np.array([True, False])
    a0 = unary.score

    def subset(obs, g, off, rows, weights):
        np.testing.assert_array_equal(rows, [0, 1])
        return a0(obs, g, off, rows, weights)

    monkeypatch.setattr(unary, "score", subset)
    result, _ = issue.project(d, tape, weights, original, update)
    np.testing.assert_allclose(result, expected)
    report = issue.patch.comparison(initial, result, update, d)
    assert report["changed"] == report["active"] == 2
    with pytest.raises(ValueError, match="unaffected"):
        issue.patch.comparison(initial, result + 1, update, d)
