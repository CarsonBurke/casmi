import numpy as np
import pytest

from casmi.isoformer.library_peaks import Ion, align_reference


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
