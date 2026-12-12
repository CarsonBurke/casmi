import numpy as np
from scipy.optimize import check_grad
from scipy.special import expit

from scripts.discovery.leader_channel_matched import fit, objective, pairs


def test_pair_likelihood_gradient_and_invariance_to_domain_offsets():
    groups = np.array([0, 0, 1, 1, 1, 2])
    y = np.array([1, 0, 0, 1, 1, 0])
    blocks = pairs(groups, y)
    assert sum(len(i) * len(j) for i, j, _ in blocks) == 3
    x = np.array([[2.0, 3.0], [0.1, 0.4], [-2.0, 1.0], [1.0, 2.0], [3.0, 1.0], [10.0, 9.0]])
    b = np.array([0.2, 0.9])
    center = np.array([1.0, 0.0])
    assert (
        check_grad(
            lambda v: objective(v, x, blocks, center)[0], lambda v: objective(v, x, blocks, center)[1], b
        )
        < 1.0e-5
    )
    shift = np.array([3.0, -2.0, 28.0])[groups, None]
    u, du = objective(b, x, blocks, center)
    v, dv = objective(b, x + shift, blocks, center)
    np.testing.assert_allclose(u, v)
    np.testing.assert_allclose(du, dv)


def test_calibrating_on_train_preserves_original_channel_mass():
    z = np.array([0.4, -0.2, -0.4, 1.1])
    x = np.array([1.0, 0.2, 0.1, 0.3])[:, None]
    y = np.array([0, 1, 1, 0])
    model = fit(("x",), z, x, pairs(np.zeros(4), y))
    fitted = np.array([model.odds(q, a) for q, a in zip(z, x, strict=True)])
    np.testing.assert_allclose(expit(z).mean(), expit(fitted).mean())
    identity = fit(("x",), z, x, [])
    np.testing.assert_allclose(identity.coef, [0.0, 1.0, 0.0], atol=1.0e-10)
