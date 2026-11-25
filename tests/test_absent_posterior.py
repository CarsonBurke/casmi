import numpy as np
import polars as pl
import pytest
from scipy.special import logit

from casmi.absent.posterior import (
    absence_features,
    candidate_log_mass,
    fit_absence,
    fit_catalogue_prior,
    fit_inverse_temperature,
    in_catalogue_gauge,
)
from casmi.metric import TIE_RTOL, place
from scripts.bayes_posterior.beam_read import pack_scores, protect_leaders
from scripts.bayes_posterior.mixed_evidence import score_gaps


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


def test_bounded_prior_allocates_mass_to_predictive_metadata_only():
    scores = np.zeros((4, 2))
    truth = np.array([[True, False]] * 4)
    features = np.array([[[1., 0.], [0., 1.]]] * 4)
    weights = fit_catalogue_prior(scores, truth, features, np.ones(4), budget=.75)
    assert weights == pytest.approx([.75, 0.], abs=1e-7)


def test_incumbent_protection_beats_place_tolerance_for_full_tie_block():
    db = np.array([[-100., -100. - 50. * TIE_RTOL], [-np.inf, -np.inf]])
    gen = np.array([[-1.], [0.]])
    guarded = protect_leaders(db, gen)
    for leader in db[0]:
        above, tied = place(guarded[0], np.array([leader]))
        assert not (above | tied).any()
    assert guarded[1, 0] == gen[1, 0]


def test_mixed_score_gaps_keep_support_and_shared_gauge():
    db = np.array([[4., 1., -np.inf]])
    gen = np.array([[6., 4.]])
    gap, mean_gap = score_gaps(db, gen)
    assert gap == pytest.approx([2.])
    assert mean_gap == pytest.approx([np.log((np.exp(6.) + np.exp(4.)) / (np.exp(4.) + np.exp(1.)))])
    assert np.allclose(score_gaps(db + 6., gen + 6.), (gap, mean_gap))


def test_posterior_maps_generated_scores_into_raw_catalogue_tie_gauge():
    raw = np.array([[-100., -100.0002]])
    gen = np.array([[2., 1.]])
    beta = .5
    db_mass, gen_mass, _ = candidate_log_mass(raw, gen, logit(np.array([.8])), np.array([.6]), beta)
    mapped = in_catalogue_gauge(raw, db_mass, gen_mass, beta)
    assert np.allclose(beta * (mapped - raw[:, :1]), gen_mass - db_mass[:, :1])
    assert place(raw[0, :1], raw[0, 1:])[1].item()
    assert not place(db_mass[0, :1], db_mass[0, 1:])[1].item()
