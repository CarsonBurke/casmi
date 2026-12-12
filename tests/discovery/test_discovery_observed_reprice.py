"""Small independent counterexamples for applying the signed native coefficient twice."""

import numpy as np
import pytest

from scripts.discovery import observed_reprice as rule


def _offers():
    groups = np.array([[0, 9, 0, -1], [2, 0, 2, 2], [-1, -1, -1, -1]], np.int32)
    native = np.array([[5, 6, 9, 0], [-20, 5, -21, -22], [0, 0, 0, 0]], np.float32)
    base = np.array([[1.5, 2.5, 4, 0], [-9, 2, -8, -7], [0, 0, 0, 0]], np.float64)
    physical = np.array([[10, 0, 8, 0], [2, 1, 2, 2], [0, 0, 0, 0]], np.float32)
    return groups, native, base, physical


def test_formula_mass_and_unweighted_native_semantics():
    g, n, p, d = _offers()
    full = p + d
    cross = full - 0.5 * 0.9092803001403809 * n.astype(np.float64)
    half = cross.copy()
    for i in range(len(g)):
        for group in np.unique(g[i][g[i] >= 0]):
            keep = g[i] == group
            half[i, keep] += np.log(np.exp(full[i, keep]).sum() / np.exp(cross[i, keep]).sum())
    for mode, expected, calibration in (
        ("unchanged", full, [0, 0, 0]),
        ("half", half, [0.5, 0, 0]),
        ("cross", cross, [0.5, 0.5, 0]),
    ):
        for name, setting in (("native", mode), ("innovation", calibration)):
            result = rule.price(g, n, p, d, dict(model=name, settings=setting))
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
            assert result.dtype == np.float64 and not result[g < 0].any()


def test_equal_measurements_retain_all_native_preferences():
    g, n, p, d = _offers()
    result = rule.price(g, n, p, d, dict(model="innovation", settings=[0.8, 0.0, 0.7]))
    np.testing.assert_allclose(result[1], p[1] + d[1], rtol=0, atol=1e-12)
    assert not np.allclose(result[0], p[0] + d[0])


@pytest.mark.parametrize(
    "policy",
    [
        {},
        dict(model="native", settings="zero"),
        dict(model="innovation", settings=[1.01, 0, 0.7]),
        dict(model="innovation", settings=[True, 0, 0]),
        dict(model="innovation", settings=[0.5, 0, float("nan")]),
    ],
)
def test_reject_mislabeled_settings(policy):
    with pytest.raises(ValueError):
        rule.price(*_offers(), policy)


def test_reject_prescaled_or_misaligned_tapes():
    g, n, p, d = _offers()
    settings = dict(model="native", settings="half")
    with pytest.raises(ValueError):
        rule.price(g, n.astype(np.float64), p, d, settings)
    n[0, -1] = 0.1
    with pytest.raises(ValueError):
        rule.price(g, n, p, d, settings)
