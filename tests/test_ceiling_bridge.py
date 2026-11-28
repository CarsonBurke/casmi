import numpy as np

from casmi.chem import ELEMENT_INDEX
from casmi.specworld.discrete_editor import align_bridge
from scripts.ceiling_audit.bridge import distances, pack_slots


def test_bridge_distance_treats_a_masked_true_edge_as_one_insertion():
    elements = np.array([[6, 6, 8]], np.int64)
    donor = np.array([[0, 2, 1], [2, 0, 0], [1, 0, 0]], np.uint8)
    truth = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.uint8)
    charge = np.full((1, 1, 3), 2, np.uint8)
    _, initial, _ = align_bridge(elements, elements[:, None], charge, donor[None, None])
    assert distances(initial[0], truth) == {
        "atom_pairs": 3, "truth_bonds": 2, "retained_bonds": 2,
        "retained_conflicts": 2, "masked_truth_bonds": 1, "zero_filled_edits": 3,
    }


def test_formula_slots_keep_packed_order_within_an_element():
    atoms = np.zeros((3, 9), np.int8)
    atoms[:, 0] = [ELEMENT_INDEX["O"], ELEMENT_INDEX["C"], ELEMENT_INDEX["C"]]
    atoms[:, 2] = [0, 2, 2]
    atoms[:, 3] = 2
    edges = np.array([[0, 2], [2, 1]], dtype=np.uint8)
    orders = np.array([1, 2], dtype=np.uint8)
    elements, _, graph = pack_slots(atoms, edges, orders, "C2H4O")
    assert elements.tolist() == [6, 6, 8]
    assert graph.tolist() == [[0, 2, 0], [2, 0, 1], [0, 1, 0]]
    assert pack_slots(atoms, edges, orders, "C2H6O") is None
