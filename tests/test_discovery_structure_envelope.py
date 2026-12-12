import numpy as np
import pytest

from scripts.discovery.structure_envelope import distance, envelope


def test_opposed_blockers_with_and_without_lexicographic_escape():
    a = np.array([0.0, 1.0, -1.0])
    b = np.array([0.0, -1.0, 1.0])
    for truth, maximum in (("A", 1.0), ("Z", 0.5)):
        scores = envelope(np.array([0, 3]), np.array([truth, "B", "C"]), [truth], np.ones(1), a, b)
        assert scores["global_rr"] == scores["per_query_rr"] == maximum
        assert scores["dominators"] == 0
        assert scores["mixed"] == int(truth == "Z")


def test_boundary_max_and_owner_oracle():
    offsets = np.arange(0, 9, 2)
    truth = ["A", "B", "C", "D"]
    keys = np.array(["A", "X", "B", "Y", "C", "Z", "E", "F"])
    v = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0])
    f = np.array([0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0])
    result = envelope(offsets, keys, truth, np.full(4, 0.25), v, f)
    assert result["dominators"] == 1 and result["reachable"] == 3
    assert result["per_query_rr"] == 0.625
    assert result["global_rr"] == 0.5


def test_channels_have_signed_boundaries():
    x = np.zeros((1, 1152), np.uint8)
    y = x.copy()
    y[0, [255, 256, 767, 768, 1024]] = [1, 3, 1, 255, 5]
    assert distance(x, y).tolist() == [[1, 3, 8, 2]]
    with pytest.raises(ValueError, match="columns"):
        distance(x, y[:, :-1])


def test_dominators_require_strict_win_both_axes_and_presence():
    from scripts.discovery.structure_blockers import blockers

    owners = np.repeat(np.arange(3), 3)
    hit = np.array([True, False, False, False, True, False, False, False, False])
    a = np.array([1, 2, 1, 3, 2, 2, 7, 8, 0])
    b = np.array([1, 2, 0, 2, 2, 3, 7, 8, 0])
    idx, active, blocked = blockers(owners, hit, a, b, 3)
    assert idx.tolist() == [0, 4, -1]
    assert np.flatnonzero(active).tolist() == [1]
    assert blocked.tolist() == [True, False, False]
