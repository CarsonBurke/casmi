from types import SimpleNamespace

import numpy as np
from scipy.special import log_softmax

from scripts.discovery import observed_innovation_slope as audit


def test_local_jacobian_differentiates_kernel_and_formula_restoration():
    rng = np.random.default_rng(8154)
    prior, native, physical = rng.normal(size=(3, 9, 7))
    g = np.full(prior.shape, 12, np.int32)
    coeff = (0.834, 0.521, 0.52)

    def score(d):
        return audit.trial.correction.price(g, native, prior, d, coeff)

    results = audit.slopes(prior, native, physical, score(physical), coeff)
    epsilon = 1.0e-5
    for j in range(g.shape[1]):
        inc = np.zeros(g.shape)
        inc[:, j] = epsilon
        plus, minus = score(physical + inc), score(physical - inc)
        diff = (plus - minus) / (2 * epsilon)
        delta = (log_softmax(plus, axis=1) - log_softmax(minus, axis=1)) / (2 * epsilon)
        np.testing.assert_allclose(results[0][:, j, :], diff[:, j, None] - diff, atol=1.0e-8)
        np.testing.assert_allclose(results[1][:, j], delta[:, j], atol=1.0e-8)
        np.testing.assert_allclose(results[2][:, j], diff[:, j], atol=1.0e-8)


def test_double_reversal_and_active_leader():
    physical = np.array([[0.5, 0.0], [1.5, 0.0], [2.2, 0.0], [1.0, 0.0]])
    prior = np.zeros_like(physical)
    native = np.broadcast_to(np.array([4.0, 0.0]), prior.shape)
    groups = np.zeros_like(prior, dtype=np.int32)
    coeff = (0.5, 0.5, 0.5)
    adjusted = audit.trial.correction.price(groups, native, prior, physical, coeff)
    np.testing.assert_array_equal((adjusted[:, 0] > adjusted[:, 1])[:3], [True, False, True])
    diff, cond, restored = audit.slopes(prior, native, physical, adjusted, coeff)
    assert (diff[:, 0, 1] < 0).any()
    m = SimpleNamespace(groups=groups, scores=prior, weighted=native, valid=groups >= 0)
    counts = audit.diagnose(m, dict(conditional=adjusted, conditional_off=physical), coeff)["counts"]
    assert counts["pairs"] == 8
    assert counts["negative_pairs"] == (diff < -audit.THRESHOLD).sum()
    assert counts["negative_conditional"] == (cond < -audit.THRESHOLD).sum()
    assert counts["negative_restored"] == (restored < -audit.THRESHOLD).sum()
