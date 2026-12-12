import numpy as np
import pytest

from scripts.discovery import branch_mass_contrast as branch


def test_orientation_agnostic_ester_requires_carbonyl_and_two_attached_carbons():
    atoms = np.zeros((5, 9), np.int8)
    atoms[:, 0] = [branch.CARBON, branch.CARBON, branch.OXYGEN, branch.OXYGEN, branch.CARBON]
    ends = np.array([[0, 1], [2, 1], [1, 3], [4, 3]], np.uint8)
    flags = np.array([[1], [2], [1], [1]], np.int8)
    assert branch.morphology(atoms, ends, flags) == (0, 0, 1)
    assert branch.morphology(atoms, ends[:, ::-1].copy(), flags) == (0, 0, 1)
    assert branch.morphology(atoms, ends[:3], flags[:3]) == (0, 0, 0)
    flags[1] = 1
    atoms[0, 4:6] = 1
    assert branch.morphology(atoms, ends, flags) == (1, 1, 0)


def test_exclude_all_labels_in_same_composition_before_counting_other_exposures():
    bits = np.array([[1], [2], [1], [1], [4]], np.uint8)
    formula = np.array([[0], [0], [0], [1], [1]], int)
    frequency = branch.frequency_distance(bits, formula, np.array([0, 3]), np.array([1, 4]))
    assert frequency.tolist() == [[1, 2, 2], [1, 2, 2]]


def test_little_changes_count_multiplicities_and_presence_correctly():
    bits = np.zeros((2, sum(branch.CHANNELS)), np.uint8)
    bits[1, [0, 256, 768, 1024]] = [1, 3, 7, 15]
    a, b = np.array([0]), np.array([1])
    assert branch.hamming(bits, a, b).tolist() == [[1, 2, 3, 4]]
    widths = np.zeros((2, branch.fingerprint.FP_DIM), np.uint8)
    widths[1, [1, 3, 4096, 6144]] = 2
    widths[0, [1, 3, 4096, 6144]] = [1, 2, 0, 45]
    assert branch.changes(widths, a, b).tolist() == [[1, 0, 1]]


def test_cosine_excludes_context_preserves_losses_and_unknowns():
    edges = np.array([0, 3, 5, 6])
    idx = np.array([4, 49151, 49152, 4, 49152, 50000], np.int32)
    values = np.array([3, 4, 1, 2, 20, 2], np.float32)
    result = branch.cosine(np.array([0, 1]), np.array([1, 2]), edges, idx, values)
    assert result[0] == pytest.approx(0.6)
    assert np.isnan(result[1])


def test_graph_membership_status_missing_does_not_classify_as_acyclic():
    layout = np.array([0, 2, 2])
    rows = np.array([0, 1])
    atoms = np.zeros((2, 9), np.int8)
    status = np.array([0, 1], np.uint8)
    edges = np.array([[0, 1]], np.uint8)
    types = np.array([[1, 0, 0]], np.int8)
    result = branch._inventory(rows, status, layout, atoms, np.array([0, 1, 1]), edges, types)
    assert result.tolist() == [[0, 0, 0], [-1, -1, -1]]
