import numpy as np

from scripts.discovery import cohort_emission as source


def test_distinct_acquisitions_preserve_peak_rows():
    array = np.array
    raw = source.base.scans.store.Measurements(
        array([1, 3, 5]),
        array([3, 4, 6, 1]),
        array([0, 3, 3, 4]),
        array([0, 1, 2, 4, 5]),
        array([72.0, 72.0, 23.0, 33.0, 72.0]),
        array([1.0, 1.0, 0.2, 1.0, 1.0]),
        array([308.0, 308.0, 308.0, 210.0]),
        array([2, 2, 1, 1]),
        array([1, 1, -1, 1]),
        array([20, 10, 30, 60]),
    )
    owner, scans = source.distinct_scans(raw, [2, 1, 0])
    assert owner.tolist() == [0, 2, 2] and scans.tolist() == [3, 0, 2]
    x = source.isolated(raw, scans)
    assert x.owner_offsets.tolist() == [0, 1, 2, 3]
    assert x.peak_off.tolist() == [0, 1, 2, 4]
    assert x.mz.tolist() == [72, 72, 23, 33]
    assert x.ce.tolist() == [60, 20, 30]
    assert x.adduct.tolist() == [1, 2, 1]


def test_held_prediction_gradient_and_zero_leakage():
    from scripts.discovery.cohort_emission_grade import leave_one, predictions

    measurements = np.log(
        np.array([[[0.1, 0.9], [0.5, 0.5]], [[0.2, 0.8], [0.8, 0.2]], [[0.6, 0.4], [0.8, 0.2]]])
    )
    owner = np.array([0, 0, 1])
    _, _, a = leave_one(owner, measurements, 2)
    changed = measurements.copy()
    changed[1] *= 2
    _, _, b = leave_one(owner, changed, 2)
    np.testing.assert_allclose(a[1:], b[1:])
    assert not np.allclose(a[0], b[0])
    direction = np.broadcast_to([0.5, -0.5], (3, 1, 2))
    step = 1e-5
    offset = direction * np.array([0.0, step, -step])[None, :, None]
    gains, gradient, _ = predictions(a, offset, measurements, direction, None)
    np.testing.assert_allclose((gains[:, 0] - gains[:, 1]) / (2 * step), gradient[:, 0], atol=1e-9)
    assert np.all(a[2] == 0)
