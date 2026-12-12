from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_cross_scale_grade as grade


def test_choice_by_marginal_priors_and_inversion():
    groups = np.array([[1, 24, 34, 1, 34], [3, 3, -1, -1, -1], [-1] * 5], np.int32)
    base = np.zeros_like(groups, dtype=float)
    old = np.array([[0, 2, 1.8, 1, 1.8], [0, 1, 0, 0, 0], [0] * 5], float)
    new = np.array([[2, 4, 0, 0, 0], [0, 4, 0, 0, 0], [0] * 5], float)
    menu = SimpleNamespace(groups=groups, scores=base, sid=np.where(groups >= 0, np.arange(5), -1))
    v = grade.rivals(menu, np.array([0, 1, 5]), old, new)
    # Group 34 is the strongest incorrect group in aggregate despite 24
    # holding the strongest single incorrect position.
    np.testing.assert_array_equal(v["formula"]["owner"], [0])
    np.testing.assert_array_equal(v["formula"]["positive"], [True])
    np.testing.assert_array_equal(v["structure"]["positive"], [True, False])
    np.testing.assert_array_equal(v["structure"]["after"], [True, False])
    np.testing.assert_array_equal(v["formula"]["after"], [True])


def test_paired_endpoints():
    x = np.linspace(0, 1, 8)
    values = {"cross": x}
    for old in grade.issue.OLD:
        values.update(
            {
                old: 0 * x,
                old + "_local": 0.1 * x,
                old + "_direction": 0.8 * x,
                old + "_formula": x,
                old + "_within": 0 * x,
            }
        )
    out = grade.attribution(values)
    for old in grade.issue.OLD:
        k = old + "_attribution_"
        np.testing.assert_allclose(out[k + "scale_after"] - out[k + "scale_before"], 0.15 * x)
        np.testing.assert_allclose(out[k + "formula_after"] - out[k + "formula_before"], x)
    rows = {k: dict(match=x > 0, nll=v) for k, v in values.items()}
    loss = {k: (v * 0.75, v * 0.25) for k, v in values.items()}
    report = grade.endpoints(np.arange(8) // 2, rows, loss, draws=64)
    for old in grade.issue.OLD:
        assert report[old]["scale"]["formula"]["delta"] == pytest.approx(0.15 * 0.25 * x[1:].mean())
        assert report[old]["residual"]["structure"]["delta"] == pytest.approx(0.9 * 0.75 * x[1:].mean())


def test_forbidden_role():
    with pytest.raises(ValueError, match="exposed"):
        grade.assess("test")
