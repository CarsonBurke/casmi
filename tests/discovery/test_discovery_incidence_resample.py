import numpy as np
from scipy.special import expit

from casmi.metric import grouped_rr
from scripts.discovery import incidence_model as model
from scripts.discovery import incidence_resample as resample


def test_weighted_calibration_equals_repeating_records():
    flags = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], bool)
    z = np.array([-8.0, -3.0, -2.0, 1.0])
    w = np.array([[1, 1, 1, 1], [0, 2, 3, 1], [3, 2, 1, 0], [0, 0, 1, 0]])
    rate = resample.rates(w, flags)
    delta = resample.shifts(w, z, rate)
    for i, v in enumerate(w):
        expected = model.excess(np.repeat(flags, v, axis=0))
        np.testing.assert_allclose(rate[i], expected)
        np.testing.assert_allclose(delta[i], model.match_rate(np.repeat(z, v), expected))
    extreme = np.array([1e-9, 0.5, 0.95, 0.999])
    shift = resample.shifts(w, z, extreme)
    actual = (expit(shift[:, None] + z) * w).sum(axis=1) / w.sum(axis=1)
    np.testing.assert_allclose(actual, extreme, rtol=1e-8, atol=1e-14)


def test_resampled_rank_includes_truth_relative_ties_cutoff_and_miss():
    score = np.r_[np.arange(24.0), -1.0, -1.0, -1.000015]
    new = np.r_[np.zeros(25, bool), np.ones(2, bool)]
    offsets = np.array([-3.0, -1e-6, 0.0, 1e-6, 3.0])
    for answer in (np.nan, 0, 24, 25, 26):
        truth = np.arange(len(score)) == answer
        expected = [np.nan_to_num(grouped_rr(np.array([0]), truth, score + new * q)[0]) for q in offsets]
        np.testing.assert_allclose(resample.rerank(score, new, truth, offsets), expected)
