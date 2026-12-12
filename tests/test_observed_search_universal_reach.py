import numpy as np

from scripts.discovery import observed_search_universal_reach as module


def test_reverse_paths_filter_direct_duplicates_cancellation_and_impossible_intermediates():
    delta = np.array([[1, -2, 0], [-1, 2, 0], [0, 0, -1], [0, 0, -2]])
    target = np.array([1, 0, 0])
    one, two = module.predecessors(target, delta)
    assert sorted(map(tuple, one)) == [(1, 0, 1), (1, 0, 2)]
    assert sorted(map(tuple, two)) == [(1, 0, 3), (1, 0, 4)]
    assert (two[:, 0] > 0).all()


def test_reverse_paths_accept_one_safe_order():
    delta = np.array([[0, 1, -3], [0, -2, 1], [0, 0, -2]])
    one, two = module.predecessors(np.array([1, 0, 1]), delta)
    assert sorted(map(tuple, one)) == [(1, 0, 3), (1, 2, 0)]
    assert (1, 1, 3) in set(map(tuple, two))
    assert (1, 0, 1) not in set(map(tuple, two))
