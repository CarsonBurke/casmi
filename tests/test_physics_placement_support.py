import numpy as np

from casmi.forward.data import ITEMS, N_CARRIER, N_LOSS
from scripts.physics.placement_support import difference, support


def test_support_uses_union_of_valid_assignments_and_cut_depth():
    unshifted = 3 * N_LOSS * N_CARRIER
    peak = np.array([0, 0, 1, 2])
    item = np.array([unshifted, ITEMS + unshifted, unshifted + N_CARRIER, unshifted + N_LOSS * N_CARRIER])
    error = np.array([0.002, 0.0001, -0.002, -0.0001])
    mz = np.array([100., 100., 100., 100.])
    got = support(4, peak, item, error, mz, np.array([3, 1]))
    np.testing.assert_array_equal(got, [[1, 1, 1, 0], [1, 0, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0]])


def test_equal_coverage_can_have_different_explanations():
    truth = np.array([[True, True, False, False]])
    rival = np.array([[False, True, True, False]])
    weights = np.array([.125, .5, .125, .25])
    np.testing.assert_array_equal(difference(truth, rival, weights), [[.125, .125, .5, .25]])
