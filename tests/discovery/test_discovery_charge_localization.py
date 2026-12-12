"""Held roster comparisons and independent, exact physical projections."""

import numpy as np
import pytest
from test_inverse_charge_tree import words

from casmi.inverse import charge_tree
from scripts.discovery import charge_localization as census


def test_route_equivalence_distinguishes_sets_from_multisets():
    row = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 5])
    code = np.array([6, 5, 5, 6, 6, 7, 8, 8, 7, 0, 1])[:, None]
    assert census.assignments(row, code, 3).tolist() == [False, True, False]
    assert census.assignments(row, code, 3, distinct=True).tolist() == [True, True, False]
    with pytest.raises(ValueError, match="unsupported"):
        census.run("unknown")


def test_native_site_occupancy_recovers_elemental_identity_across_cyclic_bonds():
    # Square ring with a branch. Selected ring cut leaves {1, 2, 4}.
    edges = np.array([[1, 4], [0, 1], [1, 2], [2, 3], [3, 0]])
    tape = words(edges)
    src = edges.ravel()
    tape[:, 0] = np.array([0, 2, 3, 0, 3], np.uint32)[src] | (8 << 10) | (1 << 7)
    descriptor, _ = charge_tree.drawing(tape)
    whole = np.zeros((1, 24), np.uint8)
    whole[0, 5:12] = [5, 128, 0, 2, 5, 1, 2]
    index = np.array([[0, 5, 0]])
    total, starts, flux, _ = census.geometry(index, whole, tape, descriptor)
    atoms = census.atoms(tape[:, 0], src)
    assert np.array_equal(total[0], atoms.sum(0))
    assert starts.tolist() == [0]
    side = flux[3] + flux[6]
    if side[0] != 3:
        side = side + total[0]
    assert np.array_equal(side, atoms[[1, 2, 4]].sum(0))
    whole[0, 8] += 1
    with pytest.raises(ValueError, match="inventory"):
        census.geometry(index, whole, tape, descriptor)


def test_power_rotation_only_changes_within_the_correct_scan():
    peaks = np.zeros((2, 3, 16), np.float32)
    peaks[..., 0] = [10, 15, 17]
    peaks[..., 1:3] = 100
    peaks[..., 3] = [0.3, 0.1, 0.6]
    peaks[..., 9] = 2
    peaks[:, 2, 5] = 1
    relative = np.zeros((2, 2, 4, 3))
    relative[0, 1, 0, 0] = 0.1
    relative[1, 1, 0, 2] = 0.1
    outcome = census.score(peaks, relative)
    assert outcome[0, 1, 0] > 0
    assert not outcome[1].any()
