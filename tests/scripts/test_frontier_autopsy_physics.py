import numpy as np
import pytest

from scripts.frontier_autopsy.physics import _aggregate, _raw_to_packed, _support


def test_packed_truncation_preserves_raw_tic_addresses():
    mz = np.array([51., 71., 90., 105.])
    raw = np.array([7., 3., 11., 1.], dtype=np.float32)
    expected = np.sqrt(raw[[0, 2]].astype(np.float64))
    expected /= expected.sum()
    np.testing.assert_array_equal(
        _raw_to_packed(mz, raw, mz[[0, 2]], expected.astype(np.float32)), [True, False, True, False]
    )
    with pytest.raises(ValueError, match="disagree"):
        _raw_to_packed(mz, raw, mz[[1, 2]], expected.astype(np.float32))


def test_native_and_tight_windows_bind_the_same_precursor_cap():
    query = np.array([20., 50., 99.5, 110.])
    predicted = np.array([20.002, 50.0005, 109.9998])
    np.testing.assert_array_equal(
        _support(predicted, query, 100., 30., .003), [True, True, False, False]
    )
    np.testing.assert_array_equal(
        _support(predicted, query, 100., 5., .001), [False, True, False, False]
    )


def test_support_partitions_raw_and_retained_tic_independently():
    intensity = np.asarray([5., 20., 30., 45.])
    kept = np.asarray([True, True, True, False])
    truth = np.asarray([True, True, True, False])
    rival = np.asarray([False, False, True, True])
    tight_truth = np.asarray([False, False, True, False])
    tight_rival = np.asarray([False, False, True, True])
    result = _aggregate([(intensity, kept, truth, rival, tight_truth, tight_rival)])
    assert result["peak_class"] == "truth_exclusive"
    assert result["tight_peak_class"] == "shared_only"
    assert result["truth_only_tic"] == pytest.approx(25 / 55)
    assert result["rival_only_tic"] == 0
    assert result["rival_only_raw_tic"] == pytest.approx(.45)
    assert result["retained_product_tic"] == pytest.approx(.55)
