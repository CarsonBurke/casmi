import numpy as np
import pytest
from scipy.special import logit, logsumexp

from casmi.models.inverse import completion_omission_fit as fit


def test_any_shared_candidate_or_family_excludes_owner():
    keep = fit.permitted(
        np.array([0, 1, 2]), np.array([[1, -1], [2, -1], [3, 4]]), np.array([0]), np.array([[4, -1]])
    )
    np.testing.assert_array_equal(keep, [False, True, False])


def test_ratio_anchored_on_proposal_probability_and_unseen_remainder():
    pos = np.array([[1.0, 1], [1, 0]])
    neg = np.array([[1.0, 0], [0, 1], [0, 0]])
    q = np.array([0.25, 0.25, 0.5])
    model = fit.fit(pos, neg, np.array([0.5, 0.1]), q, 2)
    assert model.coverage == pytest.approx(0.3)
    assert q @ np.exp(model.ratio(neg)) == pytest.approx(1.0)
    z, src, t = fit.price(model, neg[None], np.zeros((1, 2)), np.log(q)[None])
    np.testing.assert_allclose(logsumexp(z, axis=1), logsumexp(src, axis=1))
    assert np.exp(z).sum() == pytest.approx(0.6)
    assert z.max() + logit(t[0]) == pytest.approx(0.0)


def test_threshold_survival_and_degenerate_rows():
    np.testing.assert_allclose(fit.survival(np.array([0.0, 0.5, 1.0]), 0.25, 0.75), [1, 0.5, 0])
    z = np.array([[-np.inf, -np.inf], [0.0, -np.inf]])
    np.testing.assert_array_equal(fit.normalized(z), z)
