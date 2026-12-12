from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import check_grad

from scripts.discovery import prospective_reliability_fit as fit


@pytest.mark.parametrize("mode", fit.law.MODES)
def test_centered_likelihood_and_active_rows(mode):
    rng = np.random.default_rng(521)
    n = 72
    groups = np.tile([3, 5, 3, -1, 5, 4, 5], (n, 1))
    z = np.where(groups[None] >= 0, rng.normal(size=(3, *groups.shape)), 0)
    ions = np.zeros((n, 96, 16))
    ions[:, 0, [0, 1, 3, 9]] = [40, 50, 1, 1]
    grid = SimpleNamespace(mass=np.arange(12.0) + 190, reps=np.arange(12), formula=np.eye(12, 16))
    frame = fit.law.prepare(groups, z[0], z[0] + z[1], z[2], ions, grid)
    owners = np.arange(n)[::-1]
    target = rng.choice([0, 1, 2, 4, 5, 6, 7], size=n)
    pos = fit.training_rows(frame, owners, target)
    index, starts, rows, positive = pos
    matrix = fit.law.design(frame.logs[index], frame.context, frame.segment[index], mode)
    centered = matrix - matrix[positive[rows]]
    objective = fit.Loss(centered, starts, rows, mode)
    w = rng.uniform(0.1, 0.9, size=centered.shape[1])
    check = check_grad(lambda w: objective.evaluate(w)[0], lambda w: objective.evaluate(w)[1], w)
    assert check < 0.0002
    result = fit.learn(frame, pos, mode, [0.55, 0.98, 0.84])
    prices = fit.law.price(frame, mode, result["weights"])
    i = owners[target < 7]
    j = target[target < 7]
    same = groups[i] == groups[i, j, None]
    direct = np.logaddexp.reduce(np.where(same, prices[i] - prices[i, j, None], -np.inf), axis=1)
    assert result["nll"] == pytest.approx(direct.mean())
