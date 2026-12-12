import numpy as np
import pytest

from scripts.discovery import prospective_capacity as capacity


def test_matching_enforces_independent_families_and_formulas():
    left = np.array([1, 1, 2, 3, 4])
    right = np.array([9, 8, 9, 9, 9])
    assert capacity.matching(left, right) == capacity.matching(right, left) == 2
    assert capacity.matching(left[:0], right[:0]) == 0
    with pytest.raises(ValueError):
        capacity.matching(left, right[:2])


def test_only_completely_separate_families_remain():
    data = dict(
        historical=np.array([True, False, False, False]),
        previous=np.array([False, True, False, False]),
        training_exclusion=np.array([False, False, False, True]),
    )
    assert capacity.remaining(data).tolist() == [False, False, True, False]


def test_sparse_witness_uncertainty_and_flags():
    from scripts.discovery import prospective_inventory as inventory

    fields = inventory.witnesses(
        np.array([b"y", b"x", b"p", b"q"]),
        np.array([3, 2, 1, -1]),
        np.array([1, 2, 3, 4]),
        np.array([b"x", b"y", b"x", b""]),
        np.array([2, 4, 3, 2]),
        np.array([2, 1, 2, 3]),
        np.array([False, True, True, True]),
        np.array([1, 6, 2, 6], np.uint8),
    )
    assert fields["np_member"].tolist() == [True, True, False, False]
    assert fields["absent"].tolist() == [False, False, False, True]
    assert fields["unresolved"].tolist() == [False, False, True, False]
    assert not fields["own_formula_rep"].any()


def test_weak_and_strong_literature_and_uncertainty():
    from scripts.discovery import prospective_transport as transport

    lit = np.array([-1, -1, 0, 10, 11, 5, 20, -1])
    absent = np.array([True, False, False, False, False, False, False, False])
    alternative = np.array([False, False, False, False, False, True, True, True])
    unknown = np.array([False] * 7 + [True])
    assert transport.assignment(lit, absent, unknown, alternative).tolist() == [0, 3, 1, 1, 2, -1, 2, -1]
