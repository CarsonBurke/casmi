"""Balanced candidate priors, conditional assignment and numerical-only controls."""

from itertools import permutations

import numpy as np
import pytest

from scripts.v34.nomination_bias import Grid, check_shuffle, conditional, credits, fit_scores, selections
from scripts.v34.nomination_bias_features import numeric


def balanced():
    return Grid(np.arange(5) * 4, np.tile(np.arange(4), 4), np.zeros(4, int))


def test_uniform_prior_and_ties_with_selection():
    g = balanced()
    g.check()
    masks = selections(g, np.array([0.8, 0.8, 0.2, 0.2]))
    assert masks["near"].tolist() == [True, True, False, False]
    assert masks["near_cells"].all()
    paired = np.repeat([2, 1], 2)[g.candidate]
    values = credits(g.start, paired)
    np.testing.assert_allclose(values[0], [0.5, 0.75])
    np.testing.assert_allclose(values[3], [0, (1 / 3 + 1 / 4) / 2])
    for name, mask in masks.items():
        true, null = conditional(g, values, mask)
        np.testing.assert_allclose(true.mean(0), null.mean(0))
        assert true[:, 0].mean() == (0.5 if name == "near" else 0.25)
    check_shuffle(g, paired, values)


def test_query_conditional_assignment_agrees_with_all_permutations():
    g = balanced()
    cuts = np.array([True, False, True, True])
    indices = np.flatnonzero(cuts)
    v = credits(g.start, np.array([1, 0, 0, 0, 2, 4, 3, 5, 0, 1, 1, 0, 2, 3, 2, 2]))
    _, base = conditional(g, v, cuts)
    exact = np.stack([v[4 * indices + order] for order in permutations(indices)]).mean(0)
    np.testing.assert_allclose(base, exact)
    with pytest.raises(ValueError, match="repeated"):
        Grid(g.start, g.candidate // 2, g.cell).check()
    with pytest.raises(ValueError, match="invalid score"):
        credits(g.start, np.full(len(g.candidate), np.nan))


def test_only_the_forbidden_pair_channel_is_worth_half():
    g = balanced()
    paired = g.query // 2 == g.candidate // 2
    a, b = conditional(g, credits(g.start, paired), np.ones(4, bool))
    np.testing.assert_allclose(a[:, 0], 0.5)
    np.testing.assert_allclose(b[:, 0], 0.25)
    with pytest.raises(ValueError, match="folds"):
        fit_scores(np.zeros((16, 1)), g.start, g.query == g.candidate, np.arange(4))


def test_numeric_bits_do_not_see_scale_or_empty_neighbors():
    rng = np.random.default_rng(27)
    obs = rng.random((6, 16), dtype=np.float32)
    obs[:, 0] = [0, 1, 1, 1, 0, 0]
    g = rng.random((4, 4), dtype=np.float32)
    off = np.array([0, 2, 2, 5, 6])
    counts, x = numeric(obs, g, off)
    assert counts.tolist() == [1, 0, 2, 0]
    assert np.isfinite(x).all()
    assert np.array_equal(numeric(2 * obs, 4 * g, off)[1], x)
    obs[:2, 1:] = 0
    assert np.array_equal(numeric(obs, g, off)[1][1:], x[1:])


def test_products_do_not_read_peer_observations():
    from scripts.v34.nomination_bias_features import products

    g = balanced()
    rng = np.random.default_rng(15)
    chemistry = rng.random((4, 24))
    summary = rng.random((4, 5))
    x = products(g, chemistry, summary)
    summary[1:, :] += 50
    y = products(g, chemistry, summary)
    assert np.array_equal(x[:4], y[:4])
    assert not np.array_equal(x[4:], y[4:])


def test_shared_weight_removes_source_indicator_and_residuals_preserve_censoring():
    from scripts.v34.nomination_bias_features import residuals, shared_weights

    start = np.array([0, 2, 5, 7])
    off = np.array([0, 2, 4, 4, 4, 4, 5, 6])
    weights = np.array([0.1, 0.5, 0.3, 0.3, 0.9, 0.5], np.float32)
    w = shared_weights(start, off, weights)
    np.testing.assert_allclose(w, [0.2, 0.4, 0.2, 0.4, 0.7, 0.7])
    p = np.array([0, 0.4, 0.2, 1e-16, 0.7, 0.01], np.float32)
    single, double, raw = residuals(w, p)
    assert single[0] == double[0] == raw[0] == 0
    assert single[3] == double[3] == 10 < raw[3]
    with pytest.raises(ValueError, match="different measured"):
        shared_weights(start, np.array([0, 2, 3, 4, 4, 4, 5, 6]), weights)


def test_reject_other_grid_role_before_loading():
    from scripts.v34.nomination_bias_features import _load
    from scripts.v35 import provenance

    with pytest.raises(ValueError, match="unregistered fit"):
        _load(provenance.HELD, balanced())
