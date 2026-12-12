import numpy as np
import pytest

from casmi.models.isoformer.library_peaks import Ion, align_reference


def test_alignment_keeps_native_local_indices_and_measured_shift():
    q = Ion(200.0, 1, 1.0, True)
    d = Ion(190.0, 1, 1.0, True)
    query = np.array([50.0, 60.0, 86.0, 100.0, 199.5])
    donor = np.array([50.0, 76.01, 90.0, 189.5])
    actual = align_reference(query, np.ones(len(query)), q, donor, np.ones(len(donor)), d)
    assert actual.direct.tolist() == [True, False, False, False, False]
    assert actual.valid.tolist() == [True, True, True, True, False]
    assert actual.peak.shape == (5, 7)
    assert actual.peak[2, 6] == pytest.approx(0.5)
    assert actual.matched_ions == 3
    assert actual.modified_cosine > actual.cosine
    assert (actual.peak[-1] == 0).all()


def test_carrier_correction_is_distinct_from_neutral_loss_and_respects_mode():
    q, d = Ion(201.0, 1, 1.0, True), Ion(190.0, 1, 10.0, True)
    q_mz, d_mz = np.array([60.0, 90.0]), np.array([40.0, 79.0])
    q_weight, d_weight = np.ones(2), np.ones(2)
    aligned = align_reference(q_mz, q_weight, q, d_mz, d_weight, d)
    assert aligned.valid.all()
    assert (aligned.peak[:, 3] > 0).tolist() == [True, False]
    assert (aligned.peak[:, 5] > 0).tolist() == [False, True]
    opposite = align_reference(q_mz, q_weight, q, d_mz, d_weight, Ion(190.0, -1, -1.0, True))
    assert not opposite.valid.any() and not opposite.peak.any()


@pytest.mark.parametrize("delta", [14.01565, 15.99491, -18.01056, 162.05282])
def test_measured_losses_shift_at_heavy_precursor_and_keep_invariant_fragments(delta):
    query_precursor = Ion(650.0, 1, 1.0, True)
    donor_precursor = Ion(650.0 - delta, 1, 1.0, True)
    query = np.array([81.0, 250.0])
    donor = np.array([81.0, 250.0 - delta])
    aligned = align_reference(query, np.ones(2), query_precursor, donor, np.ones(2), donor_precursor)
    assert aligned.direct.tolist() == [True, False]
    assert (aligned.peak[:, 3] == 0).all()
    assert (aligned.peak[:, 5] > 0).tolist() == [False, True]
    assert aligned.matched_ions == 2


def test_shift_hypotheses_with_overlapping_windows_are_not_double_counted():
    q = Ion(650.0, 1, 1.0, True)
    d = Ion(649.99, 1, 1.0, True)
    peaks = np.array([250.0])
    direct = align_reference(peaks, np.ones(1), q, peaks, np.ones(1), d)
    assert direct.direct.all()
    assert (direct.peak[:, [3, 5]] == 0).all()

    d = Ion(636.0, 1, 1.01, True)
    shifted = align_reference(peaks, np.ones(1), q, peaks - 14.0, np.ones(1), d)
    assert not shifted.direct.any()
    assert shifted.peak[0, 5] > 0
    assert shifted.peak[0, 3] == 0
