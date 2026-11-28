import numpy as np

from casmi.chem import ELEMENT_INDEX, MONOISOTOPIC, PROTON
from casmi.e2s.graphs import MolTensors
from scripts.specworld.seeded_bridge_data import (
    IDENTITY,
    MASKED,
    adduct_masses,
    align_seed_slots,
    corrupt_seed,
    reorder_labels,
    seed_mismatch,
    witnessed_changes,
)


def _chain(n):
    graph = np.zeros((1, n, n), np.uint8)
    nodes = np.arange(n - 1)
    graph[0, nodes, nodes + 1] = graph[0, nodes + 1, nodes] = 1
    elements = np.full((1, n), 6)
    charges = np.full((1, n), 2, np.uint8)
    hydrogens = (4 - graph.sum(-1)).astype(np.uint8)
    return elements, graph, charges, hydrogens


def test_exact_and_masked_seeds_keep_observed_absences_distinct():
    elements, graph, charges, hydrogen = _chain(6)
    exact = corrupt_seed(elements, graph, charges, hydrogen, [0], seed=91)
    masked = corrupt_seed(elements, graph, charges, hydrogen, [2], seed=91, switch=False)
    assert exact.case.tolist() == [IDENTITY]
    assert masked.case.tolist() == [MASKED]
    assert masked.distance.tolist() == [2]
    np.testing.assert_array_equal(exact.bonds, graph)
    np.testing.assert_array_equal(masked.bonds, masked.bonds.transpose(0, 2, 1))
    assert masked.observed_pairs[0, 0, 2] and masked.bonds[0, 0, 2] == 0
    assert np.count_nonzero((graph > 0) & ~masked.observed_pairs) == 4


def test_fragment_mismatch_carries_unexplained_peaks_and_absent_atoms():
    elements, graph, _, hydrogen = _chain(2)
    split_mz = MONOISOTOPIC["C"] + 3 * MONOISOTOPIC["H"] + PROTON
    spectra = (
        np.array([[split_mz, 55.]]), np.array([[.75, .25]], np.float32), np.zeros((1, 2), int),
        np.ones((1, 2), bool), np.zeros((1, 1), int),
    )
    peak, atom, missing, valid = seed_mismatch(elements, hydrogen, graph, *spectra, adduct_masses({"[M+H]+": 0}))
    assert valid.tolist() == [True]
    np.testing.assert_allclose(peak[0, :, 0], [0., .25])
    np.testing.assert_allclose(atom, [[.5, .5]])
    np.testing.assert_allclose(missing, [.5])


def test_serving_slots_fix_seed_order_before_supervised_relabeling():
    c, o, n = (ELEMENT_INDEX[symbol] for symbol in "CON")
    atom_numbers = np.array([6, 6, 7, 0])
    seed = MolTensors(np.array([o, c, c]), np.array([0, -1, 0]), np.array([1, 2, 3]),
                      np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))
    target = MolTensors(np.array([c, n, c]), np.array([0, 0, -1]), np.array([3, 2, 2]),
                        np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0]]))
    source, elements, bonds, charges, hydrogens, observed, present = align_seed_slots(atom_numbers, seed)
    assert source.tolist() == [1, 2, -1, -1]
    assert elements.tolist() == [6, 6, 0, 0]
    assert charges.tolist() == [1, 2, 0, 0]
    assert present.tolist() == [True, True, False, False]
    assert observed[0, 1] and not observed[0, 2]
    mapping = np.array([2, -1, 1])
    order, new_bonds, new_charges, new_hydrogens = reorder_labels(atom_numbers, target, source, mapping)
    assert order.tolist() == [2, 0, 1, -1]
    assert witnessed_changes(seed, order, source, new_bonds, new_charges, new_hydrogens,
                             bonds, charges, hydrogens) == 6
