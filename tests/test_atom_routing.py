import numpy as np

from scripts.discovery.atom_routing import permutations


def test_interleaved_routes_ties_and_padding():
    score = np.array([[2.0, 3.0, 4.0, 4.0, 8.0], [4.0, 3.0, 2.0, 1.0, 5.0]])
    member = np.array([[True, False, False, True, False], [False] * 5])
    valid = np.array([[True] * 4 + [False], [True] * 5])
    orders = dict(permutations(score, member, valid))
    assert orders["full"][0].tolist() == [2, 3, 1, 0, 4]
    assert orders["fixed"][0].tolist() == [3, 2, 1, 0, 4]
    assert orders["listed"][0].tolist() == [3, 1, 2, 0, 4]
    assert orders["generated"][0].tolist() == [0, 2, 1, 3, 4]
    assert np.array_equal(orders["fixed"][1], orders["full"][1])
