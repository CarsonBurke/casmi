from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import selection_cross as study
from scripts.discovery.selection_cross_grade import Compositions


def test_posterior_support_and_threshold():
    groups = np.array([[2, 1, 2, 3], [6, 2, 2, -1], [1, -1, -1, -1], [-1] * 4])
    known = np.array([2, 6, 0, -1])
    value = np.array([[0.4, 0.3, 0.1, 0.2], [0.1, 0.5, 0.4, 1], [0.4, 1, 1, 1], [1] * 4])
    data = Compositions(groups, known)
    result = data.evaluate(np.log(value))
    np.testing.assert_allclose(result["formula_rr"], [1, 0.5, 0, 0])
    np.testing.assert_allclose(result["probability"], [0.5, 0.1, 0, 0])
    np.testing.assert_allclose(result["threshold"], [0.4 / 0.9, 0.5 / 0.6, 0, 0])
    np.testing.assert_array_equal(data.support, [1, 1, 0, 0])


def test_duplicate_isomers_tie_and_owner_independence():
    groups = np.array([[2, 1, 2], [2, 1, 1]])
    known = np.array([2, 2])
    value = np.array([[0.25, 0.5, 0.25], [0.9, 0.01, 0.09]])
    data = Compositions(groups, known)
    result = data.evaluate(np.log(value))
    np.testing.assert_allclose(result["formula_rr"], [0.75, 1])
    np.testing.assert_allclose(result["formula_first"], [0.5, 1])
    np.testing.assert_allclose(result["threshold"], [0.5, 0.5])


def test_prior_before_formula_normalization():
    groups = np.array([[2, 1, 2, -1], [-1] * 4])
    scores = np.array([[0.8, 0.9, 1.0, 0.0], [0.0] * 4])
    menu = SimpleNamespace(groups=groups, scores=scores, sid=groups, valid=groups >= 0)
    effects = np.zeros((len(study.cross.MODELS), *groups.shape), np.float32)
    effects[study.cross.MODELS.index("integrated"), 0, :3] = [-1, 2, 1]
    density = np.array([0.0, 2.0, 1.0])
    prices = study.price(menu, effects, density)
    np.testing.assert_allclose(prices["cross_D"][0], [1.8, 2.9, 2, 0])
    assert not prices["hierarchy_D"][1].any()
    assert not np.array_equal(prices["hierarchy_D"][0], prices["hierarchy"][0] + [1, 2, 1, 0])
    effects[0, 0, 3] = 1
    with pytest.raises(ValueError):
        study.price(menu, effects, density)
