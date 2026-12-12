from types import SimpleNamespace

import numpy as np

from casmi.models.inverse import analog_memory_anchors as a


def fixture():
    values = np.zeros((1, 96, 16), np.float32)
    values[0, :3, :4] = [[100, 200, 300, 0.2], [180, 120, 300, 0.05], [300, 0, 300, 0.75]]
    hits = np.zeros((5, 8), np.uint8)
    hits[:, 0] = [0, 0, 1, 2, 0]
    return SimpleNamespace(
        values=values,
        index=np.array([[8, 2, 0]], np.int32),
        hits=hits,
        hit_off=np.array([0, 4, 5, 5], np.int32),
    )


def test_multiple_cuts_do_not_duplicate_tic_and_common_peaks_do_not_vote_twice():
    g = fixture()
    y = a.measure(np.arange(1), g)
    assert np.allclose(y[0, 0], [1, 1, 1, 1, (2 / np.sqrt(2) + 1) / 3, 1])
    assert np.allclose(y[0, 1], [0.8, 0.5, 2 / 3, 2 / 3, 2 / 3, 0])
    assert not y[0, 2].any()


def test_shared_fractional_error_is_removed_and_signed_values_preserved():
    g = fixture()
    g.hits[2, 4:].view("<i2")[:] = [-180, -120]
    assert a._calibrated(g.hits[2], 180.0, 300.0) == 1
    g.hits[2, 4:].view("<i2")[:] = [-180, 120]
    values = a.measure(np.arange(1), g)
    assert values[0, 0, 3] < 1 and values[0, 0, 2] == 1


def test_missing_measurements_leave_zero():
    g = fixture()
    g.values[:] = 0
    assert not a.measure(np.arange(1), g).any()
