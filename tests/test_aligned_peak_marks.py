from itertools import product

import numpy as np
import pytest

from casmi.aligned.peak_marks import (
    MARK_SHAPE,
    MarkContext,
    PeakMarkModel,
    fit_mark_table,
    mark_coordinates,
    observable_log_likelihood,
    recurrence_counts,
)


def test_observable_region_exhaustive_and_censoring():
    detections = np.array([[.8, .7, .99], [.3, .1, .01]])
    laws = np.array([[[.25, .75], [.60, .40], [.5, .5]], [[.50, .50], [.20, .80], [.9, .1]]])
    observable = np.array([True, True, False])
    outcomes = np.asarray(list(product((-1, 0, 1), repeat=2)))
    results = []
    for d, law in zip(detections, laws, strict=True):
        scores = []
        for outcome in outcomes:
            observed = np.r_[outcome, 0]
            score = observable_log_likelihood(d, law, observed, observable, export_complete=True)
            indices = np.flatnonzero(outcome >= 0)
            all_bin_baseline = np.log1p(-d[:2]).sum()
            observed_odds = (np.log(d[indices] / (1 - d[indices]))
                             + np.log(law[indices, outcome[indices]])).sum()
            assert score == pytest.approx(all_bin_baseline + observed_odds, rel=0, abs=1e-12)
            assert score == observable_log_likelihood(
                d[:2], law[:2], outcome, observable[:2], export_complete=True,
            )
            assert observable_log_likelihood(d, law, observed, observable, export_complete=False) is None
            scores.append(score)
        assert np.exp(scores).sum() == pytest.approx(1, rel=0, abs=1e-12)
        results.append(observable_log_likelihood(d, law, [1, -1, 0], observable, export_complete=True))
    assert np.exp(results[0] - results[1]) == pytest.approx(4 / 3)


def test_mark_ratio_preserves_weak_peaks_and_base_peak_ties():
    mz = np.array([10, 11, 20, 30])
    intensity = np.array([1e-37, 1., .5, 1.], np.float32)
    z, mass, mark = mark_coordinates(mz, intensity, 80.)
    assert np.isfinite(z).all()
    assert (mark == MARK_SHAPE[1] - 1).tolist() == [False, True, False, True]
    counts = recurrence_counts(mz, intensity, 80., np.array([9.75, 11., 30.]))
    assert counts[0].sum() == 4
    assert counts[1].sum() == 2
    assert counts[3].sum() >= 1
    signal, background, *_ = fit_mark_table(counts)
    np.testing.assert_allclose(signal.sum(axis=-1), 1)
    np.testing.assert_allclose(background.sum(axis=-1), 1)
    ratio = np.log(signal / background)
    model = PeakMarkModel({("library",): ratio})
    group = MarkContext("library", "instrument", "adduct", (20.0,), "ev")
    _, values = model.score(mz, intensity, pmz=80., group=group)
    np.testing.assert_array_equal(values, ratio[mass, mark])
    _, unknown = model.score(mz, intensity, pmz=80., group=None)
    np.testing.assert_array_equal(unknown, 0)
