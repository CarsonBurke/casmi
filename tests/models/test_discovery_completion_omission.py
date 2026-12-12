import numpy as np
import pytest
from scipy.special import expit, logit

from casmi.models.inverse import completion_omission as om


def test_marginal_odds_are_integrated_on_class_mass():
    a, b = 0.005, 0.15
    x = np.linspace(logit(a), logit(b), 10001)
    assert om.marginal(a, b) == pytest.approx(np.trapezoid(expit(x), x) / (x[-1] - x[0]), rel=1e-6)
    with pytest.raises(ValueError):
        om.marginal(0.2, 0.1)


def test_counterfactual_sees_no_omitted_competitor():
    n = np.array([[1.0, 3.0, 2.0]], np.float32)
    p = np.array([[0.0, 6.0, 1.0]])
    q = np.array([[1.0, 8.0, 3.0]])
    groups = np.array([[5, 5, 5]], np.int32)
    live = np.ones_like(groups, bool)
    query = np.array([[0]])
    target = np.array([[1]])
    support = np.zeros((1, 15), np.float32)
    support[0, 9:13] = [-8, -5, -6, -5]

    def features(n, p, q, g, live, support, target):
        return om.signatures(
            n,
            p,
            q,
            g,
            live,
            support,
            np.ones_like(target, bool),
            query,
            np.array([[5]]),
            np.array([[3.0]]),
            np.array([[2.0]]),
            target,
        )

    left = features(n, p, q, groups, live, support, target)
    support[0, 9:13] += [5, 5, 5, 5]
    take = [0, 2]
    right = features(
        n[:, take], p[:, take], q[:, take], groups[:, take], live[:, take], support, np.array([[-1]])
    )
    np.testing.assert_array_equal(left, right)


def test_moved_certificate_must_agree():
    atoms = np.zeros((10, 9), np.int8)
    atoms[:, 2] = [3, 2, 2, 2, 3, 3, 1, 2, 3, 3]
    bond = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [0, 1], [1, 2], [2, 3], [1, 4]], np.uint8)
    types = np.zeros((8, 3), np.int8)
    types[:, 0] = 1
    seen = om.confirms(
        np.array([0, 5, 10]),
        atoms,
        np.array([0, 4, 8]),
        bond,
        types,
        np.array([0, 0]),
        np.array([3 | (1 << 10), 3 | (1 << 10)], np.uint32),
        np.array([1, 0]),
    )
    np.testing.assert_array_equal(seen, [True, False])
