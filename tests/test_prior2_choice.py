import numpy as np
from scipy.optimize import check_grad

from casmi.prior2.choice import ChoiceSets, calibrate, fingerprint_matrix, fit, objective, score
from scripts.prior2.legacy_read import cached_scores


def test_choice_gradient_and_fit():
    features = fingerprint_matrix(np.array([[1], [2], [4], [7]], dtype=np.uint64))
    plant = ChoiceSets(np.array([0, 1, 2, 0, 3, 1, 1, 2]), np.array([0, 3, 6, 8]), np.array([2., 1., 1.]))
    measured = ChoiceSets(np.array([3, 0, 1, 2, 3]), np.array([0, 3, 5]), np.array([1., 1.]))
    cases = (plant, measured)
    penalty = np.array([.001, .004, .004])
    rng = np.random.default_rng(0)
    coef = rng.normal(size=3 * features.shape[1]) * .1
    delta = check_grad(
        lambda values: objective(values, features, cases, penalty)[0],
        lambda values: objective(values, features, cases, penalty)[1],
        coef,
    )
    assert delta < 1e-6
    coefficients, diagnostics = fit(features, cases)
    np.testing.assert_allclose(score(np.array([[1], [2], [4], [7]], dtype=np.uint64), coefficients),
                               features @ coefficients.T)
    for choice, head in zip(cases, coefficients, strict=True):
        fit_loss, _ = choice.loss_gradient(features @ head)
        uniform_loss, _ = choice.loss_gradient(np.zeros(features.shape[0]))
        assert fit_loss < uniform_loss
    assert diagnostics["iterations"] > 0


def test_calibration_can_fall_back_to_uniform_under_source_shift():
    case = ChoiceSets(np.array([0, 1, 2, 1]), np.array([0, 2, 4]), np.ones(2))
    scale, loss = calibrate(np.array([.1, .9, .3]), case)
    assert scale == 0
    np.testing.assert_allclose(loss, np.log(2))


def test_packed_and_sparse_morgan_scoring_agree():
    bits = np.zeros((2, 64), dtype=np.uint8)
    ids = np.array([1, 7, 8, 35, 60, 63], np.uint16)
    offsets = np.array([0, 4, 6])
    bits[0, ids[:4]] = 1
    bits[1, ids[4:]] = 1
    weights = np.random.default_rng(0).normal(size=(2, 64))
    expected = score(np.packbits(bits, axis=1).view(np.uint64), weights)
    np.testing.assert_allclose(cached_scores(ids, offsets, np.arange(2), weights), expected)
