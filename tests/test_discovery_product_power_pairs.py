import numpy as np
import pytest

from scripts.discovery import product_power_pairs as pp


def test_same_peak_in_chain_and_ring():
    h = np.zeros((4, 8), np.uint8)
    h[:, 0] = [1, 1, 2, 0]
    h[:, 1] = [0, 32, 64, 96]
    z = pp.edges(np.array([0, 3, 3, 4]), h, np.array([[0, 2], [1, 0]]), 3, two=True)
    assert z.shape == (2, 2, 2, 3)
    assert z[0, 0].tolist() == [[0, 1, 0], [0, 0, 1]]
    assert z[0, 1].tolist() == [[0, 0, 0], [1, 0, 0]]
    assert not z[1, 0].any()


def test_movement_reports_unchanged_singletons_and_handles_ties():
    values = np.zeros((3, 4, 16), np.float32)
    values[:, :, 0] = [15, 30, 110, 130]
    values[:, :, 1:3] = 100
    values[:, :, 9] = 1
    values[:, :, 3] = [[0.4, 0.1, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25], [0.4, 0.1, 0.25, 0.25]]
    values[2, 0, 5] = 2
    z = pp.rotation(values)
    assert 0 < z[0, 2] < z[0, 1] < z[0, 0]
    assert not z[1:, 1:].any()
    desc = pp.describe(np.array([[1.02, 1.0], [9.0, 9.000002], [0.8, 0.9]]))
    assert desc["accuracy"] == 0.5 and desc["tie"] == 1
    with pytest.raises(ValueError, match="unauthorized"):
        pp.released("test")
