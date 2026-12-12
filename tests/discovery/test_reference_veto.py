import numpy as np

from scripts.discovery import reference_veto as veto


def test_signed_corrections_require_adduct_only_for_negative():
    features = np.zeros((4, 36))
    features[:, 0] = [-8.0, -8.0, 9.0, 1.0]
    features[:, 19] = [1, 0, 0, 1]
    base = np.array([[1.0, 0.0, -2.0], [-0.1, -0.2, -np.inf]])
    orders = dict(
        zip(
            veto.ARMS,
            veto.policies(base, np.array([0, 0, 0, 1]), np.array([0, 1, 2, 0]), features, np.eye(36)[0]),
            strict=True,
        )
    )
    np.testing.assert_allclose(orders["negative"], [[-1, 0, -2], [-0.1, -0.2, -np.inf]])
    np.testing.assert_allclose(orders["positive"], [[1, 0, 0], [0.4, -0.2, -np.inf]])
    np.testing.assert_allclose(orders["signed"], [[-1, 0, 0], [0.4, -0.2, -np.inf]])
    for score in orders.values():
        np.testing.assert_array_equal(score[1, 1:], base[1, 1:])


def test_rr_preserves_missing_rows():
    hit = np.array([[True, False], [False, True], [False, False]])
    np.testing.assert_array_equal(veto.rr(hit), [1, 0.5, 0])
