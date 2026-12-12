from types import SimpleNamespace

import numpy as np
import pytest

from casmi.models.inverse import composition_condition as code


def test_exact_changes_under_mixed_charges_and_absent_owners():
    species = ("[M]+", "[M+H]+", "[M-2H]2-", "[2M+Na]+")
    x = SimpleNamespace(counts=np.array([2, 0, 3]), adduct=np.array([0, 0, 1, 2, 3]))
    p = code.convention(x, species)
    assert np.all(p[1] == 0)
    owners = np.array([0, 2, 0, 2, 0, 2])
    atoms = np.zeros((6, 16), np.int32)
    atoms[:, 0] = [10, 9, 10, 8, 13, 13]
    atoms[:, 1] = np.arange(10, 16)
    atoms[:, 2:4] = 1
    atoms[1, 6] = 1
    atoms[3, 10] = 1
    actual = code.transport(p, owners, atoms)
    for i, keys in [(0, x.adduct[:2]), (2, x.adduct[2:])]:
        v = atoms[owners == i]
        expected = code.rank.chemical(v, v @ code.rank.lattice.MASS, code.rank.parity(keys, species))
        assert np.allclose(actual[owners == i], expected, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="invalid formula"):
        code.transport(p, np.array([0, -1]), atoms[:2])


def test_core_even_hydrocarbon_has_zero_cost():
    v = np.zeros((1, 16), np.int32)
    v[0, :2] = [8, 12]
    assert np.array_equal(code.transport(np.zeros((1, 2)), np.array([0]), v), np.zeros(1))
