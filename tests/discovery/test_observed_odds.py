from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_odds_grade as grade
from scripts.discovery import observed_odds_prices as issued
from scripts.discovery import observed_odds_sensitivity as slope


def sample():
    groups = np.array([[1, 0, 1, -1], [1, 1, -1, 2], [0, 0, 0, 0]])
    prior = np.array([[2.0, 0.5, -2, 0], [0, 3, 0, 4], [2, 1, 3, 0]])
    native = np.array([[-1.5, 0.25, 3, 0], [1, 0, 0, 1], [-1, 0, 1, 2]])
    sid = np.where(groups >= 0, np.arange(4), -1)
    return SimpleNamespace(groups=groups, valid=groups >= 0, scores=prior, weighted=native, sid=sid)


def test_transplants_retain_reader_identity_and_move_calibration():
    m = sample()
    current = {"reports": {k: {"calibration": [i * 0.1, 0.25, 0]} for i, k in enumerate(issued.TRAINED)}}
    old = {"coefficients": {"scalar": [0.6, 0.4, 0], "angular": [0, 0, 0]}}
    coeff = issued.calibration(current, old)
    physical = {k: np.float32(m.valid * np.arange(4) * i) for i, k in enumerate(issued.ARMS)}
    scores, _ = issued.decisions(m, physical, coeff)
    for name, v in scores.items():
        reader, calibration = name.split("_") if "_" in name else (name, name)
        a, b, _ = coeff[calibration]
        x = m.scores + physical[reader]
        for i, row in enumerate(m.groups):
            for group in np.unique(row[row >= 0]):
                use = row == group
                mass = np.exp(v[i, use]).sum()
                expected = np.exp((x - b * m.weighted)[i, use]).sum()
                assert mass == pytest.approx(expected)
                margin = v[i, use] - (x - a * m.weighted)[i, use]
                assert np.ptp(margin) < 1e-12
    assert len(set(map(frozenset, issued.COMPARISONS))) == len(issued.COMPARISONS)
    old["coefficients"]["scalar"][-1] = 0.02
    with pytest.raises(ValueError, match="invalid scalar"):
        issued.calibration(current, old)


def test_local_conditional_nll_derivative_and_curvature():
    m = sample()
    t = np.array([2, 0, 1])
    keep = m.groups == m.groups[np.arange(len(t)), t, None]
    loss, first, second = slope.moments(m.scores, m.weighted, t, keep)

    def f(eps):
        x = m.scores + eps * m.weighted
        return np.log(np.sum(keep * np.exp(x), 1)) - x[np.arange(len(t)), t]

    eps = 0.0002
    np.testing.assert_allclose(first, (f(eps) - f(-eps)) / (2 * eps), atol=1e-7)
    np.testing.assert_allclose(second, (f(eps) - 2 * loss + f(-eps)) / eps**2, atol=5e-8)


def test_signature_matches_and_effect_ties_are_distinct_sets():
    m = sample()
    signature = np.array([[0, 0, 0, -1], [0, 1, -1, 0], [1, 1, 1, 0]])
    physical = np.array([[1, 1, 2, 0], [0, 0, 0, 4], [1e-6, 0, 0, 0]], np.float32)
    t = np.array([2, 0, 1])
    report = slope.audit(m, m.scores, signature, physical, t, np.arange(3))
    assert [d["n"] for d in report.values()] == [3, 2, 2, 1, 2, 1, 2]
    intervals, valid = slope.intervals(
        np.arange(40) // 2, np.tile([1.0, -2.0], (40, 1)), np.arange(40)[:, None] > [3, 8], draws=128
    )
    assert valid == 128
    np.testing.assert_array_equal(intervals, [[1, 1], [-2, -2]])


def test_grade_turnover_ignores_absent_truth_and_separates_change_of_formula():
    m = sample()
    scores = {"scalar": m.scores, "rank": -m.scores}
    t = np.array([2, 0, 4])
    rows = grade.matched.common.outcomes(scores, m, t)
    losses = grade.matched.audit.costs(m, scores, t, rows)
    cells = grade.summary(rows, losses, np.ones(3, bool))
    assert cells["retained"] == 2
    result = cells["scores"]["rank"]
    assert result["first_gained"] == 2 and result["formula_rescues"] == 1
    assert result["paid_gained"] == result["first_lost"] == result["paid_lost"] == 0
    assert result["formula"] + result["structure"] == pytest.approx(result["total"])
