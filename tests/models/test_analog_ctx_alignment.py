import numpy as np

from casmi.analog_ctx.alignment import FragmentIndex, align_peaks, exclusive_pairs, fragment_support, project


def test_formula_and_measured_shift_align_independently():
    query = np.array([50.0, 86.01, 118.0])
    donor = np.array([50.0, 70.0, 101.97])
    a = align_peaks(query, donor, formula_delta=16.0, precursor_delta=16.025)
    assert a.donor.tolist() == [[0, -1, -1], [-1, 1, 1], [-1, -1, 2]]
    np.testing.assert_allclose(a.residual[1], [0.0, -0.01, 0.015], atol=1e-6)


def test_exclusive_pairs_omit_ambiguity_at_either_end():
    query = np.array([20.0, 40.0, 56.0, 80.0, 116.0])
    donor = np.array([20.0, 40.0, 56.0, 80.0, 100.0])
    qi, di, shifted = exclusive_pairs(query, donor, 16.0)
    assert qi.tolist() == [0, 3, 4]
    assert di.tolist() == [0, 3, 4]
    assert shifted.tolist() == [False, False, True]


def test_project_two_word_masks():
    low = np.array([1 << 5, 1 << 8], np.uint64)
    high = np.array([1 << 3, 0], np.uint64)
    projected = project(low, high, np.array([5, 67]), np.array([70, 1]))
    assert projected.tolist() == [[2, 1 << 6], [0, 0]]


def fragment(mask):
    return FragmentIndex(np.array([[1, 0]]), np.array([12.0]), np.array([0]), np.array([12.0]),
                         np.array([0, 1]), np.array([0]), np.array([mask], np.uint64), np.array([0], np.uint64))


def test_fragment_formula_support_does_not_imply_aligned_atoms():
    delta = np.zeros(2)
    assert fragment_support(fragment(1), fragment(2), 12.0, 12.0, delta, np.array([0, 1])) == (True, False)
    assert fragment_support(fragment(1), fragment(2), 12.0, 12.0, delta, np.array([1, 0])) == (True, True)
    assert fragment_support(fragment(1), fragment(2), 12.0, 12.0, delta, np.array([-1, 0])) == (True, False)
    assert fragment_support(fragment(1), fragment(2), 12.0, 12.0, np.ones(2), np.array([1, 0])) == (False, False)
