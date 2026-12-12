from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit

from scripts.discovery import incidence
from scripts.discovery import incidence_model as m


def test_witness_requires_strict_leads_on_same_new_key():
    p = SimpleNamespace(
        start=np.array([0, 3, 6]),
        new=np.tile([False, True, True], 3),
        within=np.array([[1, 1], [1, 0], [0, 1], [0, 0], [1, 1], [1, 1], [0, 0], [1, 1], [1, 1]]),
    )
    x = -np.log([1, 1, 13, 1, 4, 13, 1, 5, 16])
    wins = m.witness(p, x)
    np.testing.assert_array_equal(wins, [[False, False], [True, True], [False, True]])
    x[1] = -np.log(17)
    with pytest.raises(ValueError):
        m.witness(p, x)


def test_excess_exact_posterior_and_neutral_double_wins():
    neutral = np.zeros((5, 2), bool)
    # A Beta(1/2,1/2) top share has E[(2X-1)+] = 1/pi.
    assert m.excess(neutral) == pytest.approx(1 / (6.5 * np.pi))
    assert m.excess(neutral) == m.excess(~neutral)
    top = np.tile([True, False], (5, 1))
    assert m.excess(top) > m.excess(neutral) > m.excess(~top)


def test_calibrated_singleton_matches_bayes_and_latent_symmetry():
    win = np.array([1, 0, 1, 1, 0, 0, 0], bool)
    truth = np.array([1, 1, 1, 1, 0, 0, 0], bool)
    p = m.count_posterior(win, truth, np.array([True]))
    assert p[1] == pytest.approx((3.5 / 5) / (3.5 / 5 + 0.5 / 4))
    target = np.array([1, 0, 1, 0, 0, 0], bool)
    posterior = m.count_posterior(win, truth, target)
    np.testing.assert_allclose(posterior, m.count_posterior(win, ~truth, target)[::-1])
    np.testing.assert_allclose(posterior, m.count_posterior(~win, truth, ~target))


def test_shift_preserves_rank_and_mixture_attains_likelihood_root():
    z = np.array([-1000.0, -5.0, -3.0, 1000.0])
    for rate in [0, 0.03, 0.5, 0.999, 1]:
        shift = m.match_rate(z, rate)
        assert expit(z + shift).mean() == pytest.approx(np.clip(rate, m.EPS, 1 - m.EPS), abs=1e-11)
        np.testing.assert_allclose(np.diff(z), np.diff(z + shift))
    assert m.mixture(np.zeros(3), np.array([-10, 10])) == pytest.approx(0.5)
    assert m.mixture(np.zeros(3), np.ones(10)) == pytest.approx(1 - m.EPS)
    assert m.mixture(np.ones(3), np.ones(10)) == pytest.approx(expit(1))


def test_blind_estimates_use_no_training_labels_or_target_order():
    a = np.array([[1, 0], [0, 1], [0, 0], [0, 0], [1, 0]], bool)
    z = np.arange(5.0) - 2
    y = np.array([1, 0, 0, 0, 1], bool)
    shifts, _ = m.fit_batch(a, z, y, a, z)
    alt, _ = m.fit_batch(a, z, ~y, a[::-1], z[::-1])
    for key in set(shifts) - {"calibrated"}:
        assert shifts[key] == pytest.approx(alt[key])
    assert shifts["calibrated"] != pytest.approx(alt["calibrated"])


def test_only_held_new_logits_change():
    menu = SimpleNamespace(
        start=np.arange(0, 12, 3),
        owner=np.repeat(np.arange(4), 3),
        x={"global": np.tile([[0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 1, -np.log(14), 0, 0]], (4, 1))},
        outside={"global": np.zeros((4, 3))},
    )
    data = np.tile([[0, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]], (4, 1))
    p = incidence.anchor.model.Proposals.build(menu, data)
    prev = {"weights": {"global": [1, 1, -1, 1, 1, 1, 1, 1, 1]}, "train": 2, "test": 2}
    weights = {"within": [1, 1, 1], "discovery": [-1, 1, 1, -1]}
    train = np.array([1, 1, 0, 0], bool)
    y = np.array([True, False])
    wins = m.witness(p, menu.x["global"][:, 3])
    scores, probs, stats = incidence.issue(p, menu, prev, weights, train, ~train, wins, y)
    new = p.new & ~train[p.owner]
    for key in m.ARMS:
        delta = scores[key] - scores["anchor"]
        np.testing.assert_array_equal(delta[~new], 0)
        np.testing.assert_array_equal(probs[key][train], probs["anchor"][train])
        np.testing.assert_allclose(delta[new], stats["shift"][key], atol=1e-12)
        expected = np.clip(stats["projected"][key], m.EPS, 1 - m.EPS)
        assert probs[key][~train].mean() == pytest.approx(expected)
    with pytest.raises(ValueError):
        incidence.issue(p, menu, prev, weights, train, train, wins, y)
