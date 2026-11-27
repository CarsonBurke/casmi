import numpy as np

from scripts.diffspec_align.peaks import ALTERNATIVES, PEAKS, Acquisition, DonorPeaks, interaction, soft_observed


def test_soft_lookup_is_continuous_and_has_exact_zero_outside_window():
    q = Acquisition(np.array([100.]), np.array([.8], np.float32), 200., "[M+H]+")
    y = soft_observed(q, np.array([99.9, 99.99, 100., 100.01, 100.1]))
    assert y[0] == y[-1] == 0
    assert y[1] == y[3] < y[2]


def test_same_formula_can_have_local_shift_and_no_peaks_implies_exact_zero():
    r = Acquisition(np.array([100.]), np.array([1.], np.float32), 200., "[M+H]+")
    q = Acquisition(np.array([114.]), np.array([1.], np.float32), 200., "[M+H]+")
    no_query = Acquisition(np.empty(0), np.empty(0, np.float32), 200., "[M+H]+")
    mz = np.zeros(PEAKS)
    weights = np.zeros(PEAKS)
    mz[0], weights[0] = 100., 1.
    empty = np.zeros((PEAKS, ALTERNATIVES), dtype=np.uint64)
    peaks = DonorPeaks(mz, weights, empty, empty, 1)
    geometry = np.zeros((1, PEAKS, 5), dtype=np.float32)
    geometry[0, 0] = [.8, -.8, 14., 1., 1.]
    x, valid = interaction(q, r, peaks, geometry, ["C9H14O2"], "C9H14O2")
    assert valid[0]
    assert x[0, 0, 1] == 0. and np.isclose(x[0, 0, 2], .8, atol=.001)
    zero, valid = interaction(no_query, r, peaks, geometry, ["C9H14O2"], "C9H14O2")
    assert valid[0] and not zero.any()


def test_measured_shift_reads_precursor_displacement_even_when_formula_shift_is_zero():
    r = Acquisition(np.array([100.]), np.array([1.], np.float32), 200., "[M+H]+")
    q = Acquisition(np.array([114.]), np.array([1.], np.float32), 214., "[M+H]+")
    mz = np.zeros(PEAKS)
    weights = np.zeros(PEAKS)
    mz[0], weights[0] = 100., 1.
    bits = np.zeros((PEAKS, ALTERNATIVES), dtype=np.uint64)
    peaks = DonorPeaks(mz, weights, bits, bits, 1)
    geometry = np.zeros((1, PEAKS, 5), dtype=np.float32)
    geometry[0, 0] = [.5, -.5, 0., 1., 1.]
    formula, _ = interaction(q, r, peaks, geometry, ["C9H14O2"], "C9H14O2")
    observed, valid = interaction(q, r, peaks, geometry, ["C9H14O2"], "C9H14O2", measured_shift=True)
    assert valid[0]
    assert not formula.any()
    assert observed[0, 0, 1] == observed[0, 0, 4] == .5
