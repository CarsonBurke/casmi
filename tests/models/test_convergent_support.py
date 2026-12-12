import numpy as np
import pytest

from casmi.inverse import convergent_support as support


def test_votes_and_overlapping_equivalence():
    # X and Y have the same skeleton; Y and Z have tied Structure logits.
    # All three therefore count as one independent source.
    skel = np.array([1, 1, 2, 5], np.uint64)
    score = np.array([0, 1, 1.000001, 2.0], np.float32)
    width = np.array([2, 4, 6, 3], np.int32)
    for perm in (np.arange(4), np.array([2, 1, 3, 0])):
        counts, power = support.count(skel[perm], score[perm], width[perm])
        assert counts == (4, 3, 3, 2)
        assert power[-1] == pytest.approx(0.5 + 1 / 3)


def test_join_across_independent_roots_and_keep_old_controls():
    eq = np.arange(4, dtype=np.int32)
    layer = np.array([0, 1, 2, 2], np.int8)
    score = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    skel = np.array([1, 1, 5, 2], np.uint64)
    ptr = np.array([0, 0, 0, 2])
    width = np.array([2, 1, 2, 1], np.int32)
    control = np.array([[11, 1], [12, 2]], np.uint64)
    profile = np.array([[11, 3]], np.uint64)
    screen = np.array([[10, 1], [12, 3], [12, 4]], np.uint64)
    old = np.array([10, 13], np.uint64)
    got = support.join(0, 4, eq, score, skel, layer, ptr, width, control, profile, screen, 330, old)
    assert np.array_equal(got[0], [10, 12, 13])
    assert np.array_equal(got[1], [330, -1, 331])
    assert np.array_equal(got[2][:, -1], [1, 3, 0])
    assert np.allclose(got[3][:, -1], [0.5, 2, 0])
    assert got[-1] == (6, 2, 1, 2)
    assert len(got[4]) == 4


def test_unknown_identity_rejected():
    with pytest.raises(ValueError, match="invalid"):
        support.count(np.array([0], np.uint64), np.array([1.0], np.float32), np.array([1], np.int32))
