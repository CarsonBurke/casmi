import numpy as np

from scripts.discovery.valence_exchange_grade import rank


def test_stable_rank_reorders_with_owners_and_spends_aliases():
    who = np.array([2, 2, 2, 2, 0, 0])
    score = np.array([3, 2, 2, 1, 1, 4.0])
    hit = np.array([False, False, True, True, True, False])
    assert rank(4, who, hit, score).tolist() == [2, 0, 3, 0]
    assert not rank(4, who[:0], hit[:0], score[:0]).any()
