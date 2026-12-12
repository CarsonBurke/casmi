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
