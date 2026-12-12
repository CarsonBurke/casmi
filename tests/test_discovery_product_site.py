"""Conditional occupancy and joint decision controls."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import product_site_grade as grade
from scripts.discovery import product_site_prices as prices


def test_fixed_routing_retains_its_fit():
    params = prices.calibrated(
        dict(marginal=dict(calibration=[0.5, 0.4, 0]), routed=dict(calibration=[0.6, 0.3, 0]))
    )
    assert params["marginal"] != params["routed"]
    assert all(params["routed_" + s] == params["routed"] for s in ("fixed", "unbound", "uniform"))
    assert len(prices.COMPARISONS) == len({frozenset(p) for p in prices.COMPARISONS}) == 17


def test_empty_cross_formula_and_padding_do_not_enter_restricted_contrasts():
    g = np.array([[1, 1, 1, 3, -1], [2, 2, 2, 2, 2], [-1] * 5])
    sig = np.array([[0, 0, 2, 0, -1], [0] * 5, [-1] * 5])
    m = SimpleNamespace(groups=g, valid=g >= 0, sid=g)
    masks = grade.masks(m, np.array([1, 5, 5]), sig)
    assert np.array_equal(np.argwhere(masks["same"]), [[0, 0]])
    assert np.array_equal(np.argwhere(masks["different"]), [[0, 2]])
    assert np.array_equal(masks["formula"], masks["same"] | masks["different"])
    with pytest.raises(ValueError, match="retained"):
        grade.masks(m, np.array([4, 5, 5]), sig)
