from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from casmi.models.inverse import local_rank as rule


def test_source_odds_and_empty_roles():
    old = np.array([1.0, -np.inf, 2.0])
    new = np.array([0.0, -1.0, -np.inf, 3.0])
    for off, prior in zip(rule.interleave(old, new), rule.PRIORS, strict=True):
        p = np.exp(logsumexp(new + off) - logsumexp(np.r_[old, new + off]))
        assert p == pytest.approx(prior)
    assert not rule.interleave(old, np.array([-np.inf])).any()
    assert not rule.interleave(np.array([]), new).any()


def test_shifted_ties_and_empty_writer():
    old = np.arange(128, dtype=float) + 100
    new = np.r_[np.full(25, 2.0), 2 - rule.metric.TIE_RTOL * 10, -np.inf]
    retained = rule.potential(old, new)
    assert retained.tolist() == list(range(26))
    for prefix, _ in rule.mixed(old, new, retained):
        assert (prefix < len(old) + len(retained)).all()
    assert len(rule.potential(old, np.array([-np.inf]))) == 0


def test_independent_site_assignments_pool_by_physical_row():
    x = SimpleNamespace(names=("power",), values=np.array([[1.0], [2.5], [5.0]]))
    links = {"incidence": np.array([0, 1, 0]), "slots": np.array([2, 7])}
    assert np.allclose(rule.powers(x, links, "power"), [3.0, 2.5])
