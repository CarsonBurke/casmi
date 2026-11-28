import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX
from casmi.e2s.graphs import MolTensors
from scripts.specworld.measure_w1_seed_distance import _bounds, _near_certificate, _owners, _summary


def test_distance_carries_node_and_bond_changes_with_element_matching():
    elements = np.full(2, ELEMENT_INDEX["C"], np.int8)
    charges = np.zeros(2, np.int8)
    a = MolTensors(elements, charges, np.full(2, 3), np.array([[0, 1], [1, 0]], np.uint8))
    b = MolTensors(elements, charges, np.full(2, 2), np.array([[0, 2], [2, 0]], np.uint8))
    measure = _bounds(a, b)
    assert measure == {"lower": 3, "upper": 3, "atom_changes": 0, "bond_changes": 1,
                       "node_changes": 2, "same_formula": False}


def test_exact_threshold_uses_the_same_atom_and_node_accounting():
    carbon = ELEMENT_INDEX["C"]
    methane = MolTensors(np.array([carbon], np.int8), np.zeros(1, np.int8), np.array([4], np.int8),
                         np.zeros((1, 1), np.uint8))
    ethane = MolTensors(np.array([carbon, carbon], np.int8), np.zeros(2, np.int8), np.array([3, 3], np.int8),
                        np.array([[0, 1], [1, 0]], np.uint8))
    for a, b in ((methane, ethane), (ethane, methane)):
        result = _near_certificate(a, b)
        assert result == {"lower": 4, "upper": 4, "atom_changes": 1, "bond_changes": 1, "node_changes": 2}


def test_nearest_bound_keeps_unsupported_and_seen_exact_separate():
    cohort = pl.DataFrame({"qid": [1, 2, 3, 4], "family": [0, 1, 2, 3], "c3_copy_exposed": [False] * 4})
    pairs = pl.DataFrame({"qid": [1, 1, 2, 2, 3], "source": ["engine"] * 5, "rank": [1, 2, 1, 2, 1],
                          "lower": [10, 0, 9, None, 8], "upper": [13, 0, 13, None, 10],
                          "exact_key": [False, True, False, False, False], "same_formula": [False] * 5})
    summary = _summary(_owners(cohort, pairs))["engine"]
    assert summary["rank1"]["status"] == {"no_offer": 1, "certified_far": 3}
    assert summary["nearest"]["status"] == {"no_offer": 1, "certified_far": 1,
                                           "certified_near": 1, "unresolved": 1}
    assert summary["nearest"]["without_archived_exact"]["owners"] == 3
