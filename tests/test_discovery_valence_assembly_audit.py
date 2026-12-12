import numpy as np
import pytest

from scripts.discovery import valence_assembly_audit as audit


def test_occurrences_unique_across_ends_cells_and_donor_order():
    cases = dict(
        off=np.arange(5),
        route=np.array([1, 0, 1], np.uint8),
        terminal=np.array([[0, 1, 0, 1], [0, 0, 2, 3], [2, 0, 0, 1]]),
        terminal_off=np.array([0, 2, 3, 3]),
        block=np.array([[0, 3], [0, 1], [2, 0], [3, 1], [2, 1]]),
        block_off=np.array([0, 2, 4, 5]),
    )
    assert audit.frequencies(cases).tolist() == [[1, 1, 1, 0], [1, 0, 1, 1]]
    cases["terminal"][0, 1] = -1
    with pytest.raises(ValueError, match="posting"):
        audit.frequencies(cases)


def test_families_fail_closed_even_within_eligible_half():
    f = np.array([1, 2, 1, 3])
    route = np.array([0, 1, 0, 0])
    assert audit.families(route, f, np.array([2, 3, 2, 1])) == 3
    with pytest.raises(ValueError, match="exposure"):
        audit.families(route, f, np.array([1, 3, 2, 1]))
    with pytest.raises(ValueError, match="producer"):
        audit.families(route, f, np.array([1, 3, 4, 1]))


def test_inventory_separates_charge_and_port_from_hydrogen():
    code = np.array([1, 6 + (15 << 8) + (2 << 13) + (1 << 20)], np.int32)
    vec = np.zeros((1, 17), np.int16)
    vec[0, [0, 1, -1]] = [1, 2, -1]
    args = code, np.array([0, 2]), np.array([0]), vec, np.array([1])
    audit.inventories.py_func(*args)
    vec[0, -1] = 0
    with pytest.raises(ValueError, match="charge"):
        audit.inventories.py_func(*args)
