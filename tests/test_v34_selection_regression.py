"""Training-only checks against explicit marker posteriors from the v34 nomination protocol."""

import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import log_softmax, softmax

from scripts.v34 import nomination_fit as train
from scripts.v34 import nomination_model as issuer


def _transitions(weights):
    # Rows are possible answers, columns are nominated incumbents.
    matrix = np.tile(weights, (len(weights), 1))
    np.fill_diagonal(matrix, 0)
    matrix *= 0.1 / matrix.sum(axis=1, keepdims=True)
    np.fill_diagonal(matrix, 0.9)
    return matrix


def _enumerate(raw, logits, answer, arm):
    uniform = _transitions(np.ones(len(raw)))
    biased = _transitions(0.1 / len(raw) + 0.9 * softmax(3.5810138790051314 * raw))
    draw = (uniform if arm == "independent" else biased)[answer]
    assumed = biased if arm == "selection" else uniform
    # First column is unconditional. Normalize each other column given its marker.
    joint = logits[:, None] + np.log(np.column_stack((np.ones(len(raw)), assumed)))
    posterior = log_softmax(joint, axis=0)
    mixture = 0.5 * np.r_[1, draw]
    gradient = np.exp(posterior) @ mixture
    gradient[answer] -= 1
    return -posterior[answer] @ mixture, gradient, draw


@pytest.mark.parametrize("arm", ["independent", "nominee", "selection"])
def test_extreme_marker_likelihood(arm):
    # A confidently wrong favorite, a tie, and a confidently correct favorite.
    start = np.array([0, 4, 46, 174])
    target = np.array([3, 4, 117])
    raw = np.full(start[-1], -1000.0)
    raw[[1, 4, 17, 117]] = 1000
    logits = raw.copy()
    logits[[2, 17, 49]] = [999, 1001, 999]
    slate = train.Choice.make(start, target)
    law = train.marker(slate, raw, arm)
    loss, gradient = train.choice_loss(logits, slate, law)
    expected = 0.0
    for a, b, y in zip(start[:-1], start[1:], target, strict=True):
        cost, derivative, draw = _enumerate(raw[a:b], logits[a:b], y - a, arm)
        expected += cost
        np.testing.assert_allclose(law[2][a:b], draw, rtol=1e-12)
        np.testing.assert_allclose(gradient[a:b], derivative, atol=1e-13)
    assert loss == pytest.approx(expected, rel=1e-13)


def test_ragged_fit_matches_enumerated_coefficients_after_exchange():
    # Two cells, one scan per source. A shared ion leaves only two varying globals.
    cells = [
        [[1000, 1], [-1000, 2]],
        [[3, 2], [1, -2]],
        [[-1000, 1], [1000, 0], [1000, 2], [-2, -1]],
        [[0, -2], [1, 3], [2, 1], [-2, 0]],
        [[-1, 0], [2, 1], [1, -2], [1, 1]],
        [[0, 1], [2, 3], [-2, 0], [0, -1]],
    ]
    rows = [np.asarray(row, dtype=float) for row in cells]
    centered = [x - x.mean(axis=0) for x in rows]
    scale = np.sqrt(np.mean([(x**2).mean(axis=0) for x in centered], axis=0))
    designs = [x / scale for x in centered]

    def reference(beta, arm):
        loss, gradient = 6 * (beta @ beta), 12 * beta
        for raw, x, y in zip(rows, designs, [0, 1, 0, 1, 2, 3], strict=True):
            cost, dz, _ = _enumerate(raw[:, 0], raw[:, 0] + x @ beta, y, arm)
            loss += cost
            gradient += x.T @ dz
        return loss, gradient

    start = np.r_[0, np.cumsum(list(map(len, rows)))]
    candidates = np.array([0, 1] * 2 + [2, 3, 4, 5] * 4)
    scores = np.pad(np.vstack(rows), ((0, 0), (0, 2)))
    obs = np.zeros((len(scores), 16))
    obs[:, [0, 1, 4, 7]] = 1
    obs[:, 14:] = scores[:, 1::-1]
    off = np.arange(len(scores) + 1)
    grid = {"start": start, "candidate": candidates, "global": scores, "ion_off": off, "obs": obs}
    pair = train.fit(train.pairs(grid), ("pair",))
    expected = {}
    for arm in ("independent", "nominee", "selection"):
        solution = root(lambda beta, name: reference(beta, name)[1], np.zeros(2), args=(arm,))
        assert solution.success
        expected[arm] = solution.x, reference(solution.x, arm)[0]

    identity = np.arange(len(scores))
    exchange = np.concatenate([identity[a:b][::-1] for a, b in zip(start[:-1], start[1:], strict=True)])
    for order in (identity, exchange):
        reordered = {**grid, "candidate": candidates[order], "global": scores[order], "obs": obs[order]}
        fitted = pair | train.fit(reordered, issuer.ARMS[2:])
        issued = issuer.predict(fitted, start, off, obs[order], scores[order])
        for arm, (beta, cost) in expected.items():
            model = fitted[arm]
            np.testing.assert_allclose(model["scale"][:2], scale)
            np.testing.assert_allclose(model["beta"][:2], beta, atol=2e-6)
            np.testing.assert_allclose(model["beta"][2:], 0, atol=1e-13)
            assert model["cost"] == pytest.approx(cost, abs=1e-9)
            logits = scores[:, 0] + np.vstack(designs) @ beta
            np.testing.assert_allclose(issued[arm], logits[order], rtol=0, atol=1e-5)
