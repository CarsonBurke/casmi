"""Signed leader peer coverage and deletion controls."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import trajectory_contrast_grade as grade
from scripts.discovery import trajectory_contrast_stability as stability


def test_exposure_excludes_padding_and_respects_formula_and_support():
    groups = np.array([[0, 0, 0, 1], [1, 1, 2, -1], [-1] * 4])
    m = SimpleNamespace(groups=groups, valid=groups >= 0)
    z = np.array([[1, 1, 2, 0], [-1, -2, -3, 0], [0] * 4])
    exact = np.array([[0, 0, 2, 3], [0, 0, 2, -1], [-1] * 4], np.int8)
    direct = exact.copy()
    direct[0, 2] = 0
    a = dict(exact=exact, direct=direct)
    assert grade.peers(m, z, a) == dict(active=2, exact=1, direct=2)
    direct[1, 2] = 0
    with pytest.raises(ValueError, match="mixed formula"):
        grade.peers(m, z, a)


def test_deletion_preserves_odds_and_separates_price_from_removal():
    z = np.array([[0.0, 3.0, 1.0, 0.1], [1.0, 3.0, 0.0, 0.0]])
    g = np.array([[0, 0, 0, 1], [1, 2, -1, -1]])
    c = np.array([[0, 0, 0, 3], [0, 1, -1, -1]], dtype=np.int8)
    m = SimpleNamespace(
        valid=g >= 0, groups=g, scores=z, weighted=z * 0.1, positions=np.arange(z.size).reshape(z.shape)
    )
    coeff = (0.5, 0.2, 0.0)
    inc = np.zeros_like(z)
    delta = np.array([[6.0, -1.0, 1.0, 0.0], [0.0] * 4])
    base = stability.native.price(g, m.weighted, z, inc, coeff)
    score = stability.classes.restore(base, delta, c)
    result = stability.evaluate(m, inc, coeff, base, delta, c, score, widths=(2,))["2"]
    assert result["dropped_winner"] == 1
    assert result["odds_error"] < 1e-12
    assert result["only_class"]["affected"] == 1
