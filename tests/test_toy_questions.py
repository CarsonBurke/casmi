import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/toys"))
from question_data import bag_channels
from question_model import normal_odds, tree_scores


def test_conditional_density_matches_block_solve():
    mean = np.array([0.2, 0.45, 0.7])
    cov = np.array([[0.3, 0.1, 0.05], [0.1, 0.5, -0.09], [0.05, -0.09, 0.4]])
    coef = np.linalg.solve(cov[:2, :2], cov[:2, 2])
    mu = mean[2] + coef @ ([1, 0] - mean[:2])
    var = cov[2, 2] - coef @ cov[:2, 2]
    np.testing.assert_allclose(normal_odds(mean, cov, 2, 1, 0, 0, 1), (mu - 0.5) / var)


def test_probability_conservation_collision_uniform_dropout():
    z = np.array([[0, 0], [0, 0], [1, 0], [1, 1], [1, 0]], np.uint8)
    prior = np.array([[0.3, 0.4], [0.3, 0.4]])
    mu = prior.copy()
    mu[0] = [0.3, 0.85]
    cov = np.tile(np.diag([0.2, 0.3]), (2, 1, 1))
    score, gain, n = tree_scores(z, 3, np.ones(2), mu, prior, cov, cov, np.ones(2), np.array([True, True]))
    np.testing.assert_allclose(np.exp(score).sum(1), len(z))
    np.testing.assert_array_equal(score[1], 0)
    np.testing.assert_allclose(score[0, 0], score[0, 1])
    np.testing.assert_allclose(score[:, 3], gain.sum(1))
    assert np.argmax(score[0]) == 3 and n.sum() == 2


def test_mass_channels_remove_precursor_and_preserve_polarity():
    args = (
        np.array([[0], [1]]),
        np.array([0, 2, 4]),
        np.array([25.0, 99.0, 25.0, 99.0]),
        np.ones(4),
        np.array([100.0, 100.0]),
        np.array([1, -1]),
    )
    w, ix, off = bag_channels(*args)
    np.testing.assert_array_equal(off, [0, 2, 4])
    np.testing.assert_array_equal(ix, [500, 21501, 40502, 61503])
    np.testing.assert_array_equal(w, np.ones(4))


def test_correlated_answer_density_identifies_measured_code():
    from question_model import bernoulli_evidence, joint_answers

    z = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=np.float32)
    noisy = 0.1 + 0.8 * z
    model = joint_answers(np.tile(z, (32, 1)), np.tile(noisy, (32, 1)), noisy)
    zz = (z - model.graph_mean) @ model.graph_projection
    assert [model.scores(zz, j).argmax() for j in range(4)] == list(range(4))
    odds, grad = bernoulli_evidence(z, noisy, noisy)
    np.testing.assert_array_equal(odds > 0, z)
    assert grad < 1e-4
