import numpy as np

from casmi.analog_ctx.alignment import FragmentIndex
from casmi.chem import parse_adduct
from scripts.diffspec_align.peaks import (
    ALTERNATIVES,
    PEAKS,
    Acquisition,
    DonorPeaks,
    fragments_for_peak,
    interaction,
    reference_peaks,
    soft_observed,
)


def test_soft_lookup_is_continuous_and_has_exact_zero_outside_window():
    q = Acquisition(np.array([100.]), np.array([.8], np.float32), 200., "[M+H]+")
    y = soft_observed(q, np.array([99.9, 99.99, 100., 100.01, 100.1]))
    assert y[0] == y[-1] == 0
    assert y[1] == y[3] < y[2]


def test_compiled_reference_preserves_duplicate_mask_ties_and_carrier_alternatives():
    seed = np.random.default_rng(76)
    ions = tuple(map(parse_adduct, ("[M+Na]+", "[M+H]+")))
    measured = np.array([80., 100., 150., 250.])
    masses = np.sort(np.asarray([carrier.neutral_mass(p) + shift for p in measured for carrier in ions
                                 for shift in (-.009, -.002, 0., .002, .009)]))
    repeated = 20
    words = seed.integers(0, 20, (len(masses) * repeated, 2), dtype=np.uint64)
    words[::7, 1] = 1 << 9  # Outside the 68-atom witness.
    index = FragmentIndex(np.empty((len(masses), 0)), masses, np.arange(len(masses)), masses,
                          np.arange(0, (len(masses) + 1) * repeated, repeated), np.arange(len(words)),
                          words[:, 0].copy(), words[:, 1].copy())
    observed = Acquisition(measured, np.array([.5, .4, .9, .4], np.float32), 300., "[M+Na]+")
    result = reference_peaks(observed, index, 68)
    expected = []
    for p in np.argsort(-observed.weight, kind="stable"):
        best = {}
        for i, ion in enumerate(ions):
            for distance, lo, hi in fragments_for_peak(index, ion.neutral_mass(measured[p]), 68):
                best[lo, hi] = min(distance + .003 * i, best.get((lo, hi), np.inf))
        expected.append([(lo, hi) for _, lo, hi in sorted((e, *mask) for mask, e in best.items())[:ALTERNATIVES]])
    actual = np.stack((result.low[:result.supported], result.high[:result.supported]), axis=-1)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(result.mz[:result.supported], measured[[2, 0, 1, 3]])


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
