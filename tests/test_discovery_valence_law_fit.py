import numpy as np

from scripts.discovery import valence_law_fit as fit


def test_regularized_target_with_aliases_and_nonuniform_slates():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.0], [0.0, 1.0], [2.0, -5.0]])
    idx = np.array([0, 2])
    count = np.array([2, 3])
    y = np.array([1.0, 0.0, 0.5, 0.0, 0.5])

    def f(beta):
        return fit.objective(beta, X, idx, count, y)

    beta = np.array([-0.35, 1.8])
    _, grad = f(beta)
    for j, delta in enumerate(1e-6 * np.eye(2)):
        assert abs((f(beta + delta)[0] - f(beta - delta)[0]) / 2e-6 - grad[j]) < 1e-7
