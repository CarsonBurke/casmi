"""Independent small checks of the deployment contracts."""

import numpy as np
import pytest
import torch

from scripts.discovery import observed_upgrade_reader as service


def example():
    g = np.array([[56, 7, 56, 10, 7], [-1] * 5, [3, 3, 3, -1, -1]], np.int32)
    rng = np.random.default_rng(7)
    x = rng.normal(size=g.shape)
    y = rng.uniform(-10, 10, size=(2, *g.shape)).astype(np.float32)
    x[g < 0] = 0
    y[:, g < 0] = 0
    return g, x, y


def test_integrate_only_between_physical_groups():
    g, x, y = example()
    nominal = service.prices(g, x, y, "nominal")
    combined = service.prices(g, x, y, "integrated")
    posterior = service.prices(g, x, y, "hierarchy")
    np.testing.assert_array_equal(nominal, x + y[0])
    np.testing.assert_array_equal(combined, x + y[1])
    assert not posterior[g < 0].any()
    for i, row in enumerate(g):
        if (row < 0).all():
            continue

        def totals(z, i=i, row=row):
            return np.log(np.exp(z[i, row >= 0]).sum())

        assert totals(posterior) == pytest.approx(totals(nominal), abs=1.0e-11)
        for group in set(row[row >= 0]):
            look = row == group
            actual = posterior[i, look]
            np.testing.assert_allclose(
                actual - actual[0], nominal[i, look] - nominal[i, look][0], atol=1.0e-11, rtol=0
            )
            probability = np.exp(actual - totals(posterior)).sum()
            expected = np.exp(combined[i, look] - totals(combined)).sum()
            assert probability == pytest.approx(expected, abs=1.0e-11)


def test_no_extra_temperature_or_lossy_subtraction():
    g = np.array([[1, 2]])
    x = np.array([[0.0, 0.0]], np.float64)
    q = np.array([[[120.0, 1.0]], [[0.000001, 1.0]]], np.float32)
    scores = service.prices(g, x, q, "hierarchy")
    assert scores[0, 0] - scores[0, 1] == pytest.approx(float(q[1, 0, 0]) - 1.0, abs=1.0e-11)
    with pytest.raises(ValueError):
        service.prices(g, x.astype(np.float32), q, "hierarchy")
    with pytest.raises(ValueError):
        service.prices(g, x, q.astype(np.float64), "nominal")


def test_one_shift_commutes_with_formula_policy_in_odds():
    g, x, y = example()
    d = np.linspace(0, 1, 64)
    altered = service.shift(x, g, d)
    assert service.shift(x, g, None) is x
    assert altered.dtype == np.float64 and not altered[g < 0].any()
    diff = service.prices(g, altered, y, "hierarchy") - service.prices(g, x, y, "hierarchy")
    for row, v in zip(g, diff, strict=True):
        ok = row >= 0
        if ok.any():
            relative = v[ok] - d[row[ok]]
            np.testing.assert_allclose(relative, relative[0], atol=1.0e-11, rtol=0)
    with pytest.raises(ValueError):
        service.shift(x, g, d[:2])


def test_policy_and_padding_fail_closed():
    g, x, y = example()
    for arm in ("repeat", "cross", "separated"):
        service.Contract(arm, "hierarchy", "fixed")
    for config in (
        ("combined", "nominal", "none"),
        ("repeat", "joint", "none"),
        ("cross", "nominal", "both"),
    ):
        with pytest.raises(ValueError):
            service.Contract(*config)
    y[0, 1, 0] = 1.0
    with pytest.raises(ValueError):
        service.prices(g, x, y, "integrated")


def test_one_state_and_no_cross_arm_keys():
    state = service.cross_formula.Reader("separated").state_dict()
    net = service.network(state, "separated")
    assert not net.training and all(torch.equal(state[k], v) for k, v in net.state_dict().items())
    with pytest.raises(RuntimeError):
        service.network({"separated": state, "alternate": state}, "separated")
