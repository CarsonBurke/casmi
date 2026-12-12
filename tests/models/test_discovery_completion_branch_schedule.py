import numpy as np
import pytest

from casmi.models.inverse import completion_branch_schedule as law


@pytest.mark.slow(reason="compile exact sparse episode packing")
def test_multiple_donors_and_repeated_graphs_preserve_all_positions():
    owner = np.array([2, 4, 3, 2, 5, 6, 1], np.int16)
    start = np.array([0, 0, 0, 3, 3, 6, 7])
    width = np.array([3, 3, 3, 3, 3, 1, 0])
    ids = np.array([0, 1, 2, 0, 3, 2, 4])
    p, address, start2, users = law.assignment(owner, start, width, ids, 5)
    assert p[-1] == 16 and address[-1] == -1
    assert len(users) == 13 and start2.tolist() == [0, 4, 7, 11, 13, 13]
    assert np.array_equal(users[address[:-1]], np.repeat(owner, width)[:-1])
    assert address[0] == address[9] and address[2] == address[11]
    prior = law.reuse(np.array([1, -1, 1, 1]), np.array([2, 4, 4, 3]), start2, users)
    assert np.array_equal(prior[4:7], [0, 2, 3])
    assert np.array_equal(law.active(start2, prior), [0, 2, 3])


def test_triangle_orientation_exception():
    offsets = np.array([0, 2, 4, 6])
    assert law.triangles(offsets, np.array([1, 2, 0, 2, 0, 1]))
    assert not law.triangles(np.array([0, 1, 3, 4]), np.array([1, 0, 2, 1]))
