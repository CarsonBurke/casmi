import numpy as np
import polars as pl
import pytest
from scipy.special import logit

from casmi.absent.posterior import absence_features, candidate_log_mass, fit_absence, fit_inverse_temperature
from scripts.bayes_posterior.beam_read import pack_scores


def test_posterior_keeps_unissued_mass_and_independent_score_gauges():
    db = np.array([[5., -np.inf], [3., 1.], [-np.inf, -np.inf]])
    generated = np.array([[31., -np.inf], [-np.inf, -np.inf], [0., 2.]])
    p = logit(np.array([.8, .5, .05]))
    h = np.array([.1, .99, .5])
    left, right, outside = candidate_log_mass(db, generated, p, h)
    assert np.exp([left[0, 0], right[0, 0], outside[0]]) == pytest.approx([.2, .08, .72])
    assert np.exp(outside[1:]) == pytest.approx([.5, .5])
    assert np.exp(left).sum(1) + np.exp(right).sum(1) + np.exp(outside) == pytest.approx([1., 1., 1.])
    shifted = candidate_log_mass(db + np.array([[9.], [3.], [8.]]), generated - 20., p, h)
    for first, second in zip((left, right, outside), shifted, strict=True):
        assert np.allclose(first, second)


def test_absence_features_handle_finite_ties_and_empty_bags():
    scores = np.array([[2., 2., -np.inf], [3., -np.inf, -np.inf], [-np.inf, -np.inf, -np.inf]])
    z = np.array([5., 0., np.nan])
    features = absence_features(scores, z)
    assert features[0] == pytest.approx([3. - np.log(2), 0., 1.])
    assert features[1] == pytest.approx([-3., 0., 0.])
    assert features[2].tolist() == [np.inf, 0., -0.]
    assert np.allclose(features, absence_features(scores + 9., z + 9.))


def test_temperature_and_absence_fit_have_finite_predictive_parameters():
    x = np.arange(10, dtype=float).reshape(-1, 1)
    model = fit_absence(x, x[:, 0] >= 5.)
    assert np.all(np.diff(model.log_odds(x)) > 0.)
    row = np.array([[1., 0., -np.inf], [3., 0., -np.inf], [0., 1., -np.inf]])
    truth = np.array([[True, False, False]] * 3)
    assert 0. < fit_inverse_temperature(row, truth) < np.exp(4.)


def test_pack_preserves_missing_queries_and_exact_scatter():
    rows = pl.DataFrame({"qid": [1, 1, 3], "score": [.1, .4, .3], "is_true": [False, True, True]})
    packed = pack_scores(np.array([1, 2, 3]), rows)
    assert packed.scores.shape == (3, 2)
    assert np.isneginf(packed.scores[1]).all()
    assert packed.unpack(packed.scores).tolist() == rows["score"].to_list()
    assert packed.unpack(packed.truth).tolist() == rows["is_true"].to_list()
