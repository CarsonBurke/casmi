import numpy as np
import pytest

from casmi.core import chem
from casmi.models.inverse import universal_composition as u


def formula(s):
    return chem.formula_vector(chem.parse_formula(s)).astype(np.int32)


def test_coverage_matches_independent_small_enumeration():
    tails = np.unique(
        np.array([formula(s)[2:] for s in ("CH4", "CN", "CO", "CO3", "CN2O", "CCl", "CB", "CSi", "CNa")]),
        axis=0,
    )
    table = u.prepare(tails)
    full = np.array([[c, h, *t] for c in range(1, 16) for h in range(48) for t in tails], np.int32)
    mass = np.array(
        [formula(s) @ u.MASS for s in ("C7H6O3", "C7H5Cl", "C6H12Na", "C5H4N2O", "C8H7B", "C3H10Si")]
    )
    centers = np.r_[mass, mass + 0.0005, 120.0, 120.0]
    member = np.zeros(len(centers), np.int32)
    member[0] = chem.ELEMENT_INDEX["Cl"]
    needs = np.zeros(len(member), np.int32)
    needs[0] = 1
    bands = u.regions(centers, np.full(len(member), 0.035), member, needs)
    ok = u.compatible(full, bands)
    blocks = list(u.candidates(bands, table=table, block=2))
    actual = np.vstack(blocks)
    assert sorted(map(tuple, actual)) == sorted(map(tuple, full[ok]))
    assert all(0 < len(z) <= 2 for z in blocks)
    assert tuple(formula("C7H6O3")) in set(map(tuple, actual))
    assert tuple(formula("C10")) in set(map(tuple, actual))


def test_highest_bound_and_charge_variants():
    v = np.stack(
        [
            formula(s)
            for s in ("C5H12", "C5H13", "C5H14", "C5H15", "C7N8O16P6", "C7N8O16P7", "C7N8O88", "C7N8O89")
        ]
    )
    assert u.admissible(v).tolist() == [True, True, True, False, True, False, True, False]
    scope = np.array([[i] * 12 for i in (0, 1)])
    assert any(a.sum() == 0 and k == u.CAP for a, k in u._extras())
    assert u.cost(np.pad(scope, ((0, 0), (4, 0)))).tolist() == [0, int(u.FIRST.sum())]


def test_dimer_charge_and_wide_declared_window():
    v = formula("C7H11NO3")
    masses = v @ u.MASS
    table = u.prepare(v[None, 2:])
    for name in ("[M]+", "[2M+Na]+", "[M+2H]2+", "[M-H]-"):
        mz = chem.parse_adduct(name).ion_mz(masses)
        key = np.array([0])
        tight = u.branches(key, np.array([mz * 1.00006]), (name,), broad=False)[0]
        broad = u.branches(key, np.array([mz * 1.00006]), (name,), broad=True)[0]
        assert not u.compatible(v[None], tight)[0]
        assert u.compatible(v[None], broad)[0]
        assert tuple(v) in set(map(tuple, np.vstack(list(u.candidates(broad, table)))))


def test_empty_and_invalid_axes():
    v = formula("C7H6O3")
    table = u.prepare(v[None, 2:])
    bands = u.branches(np.empty(0, np.int32), np.empty(0), ())[0]
    assert not list(u.candidates(bands, table))
    with pytest.raises(ValueError, match="invalid offsets"):
        list(u.candidates(bands, table, offsets=np.array([0, 1])))
    with pytest.raises(ValueError, match="bad measurement"):
        u.branches(np.array([-1]), np.array([1.0]), ("[M]+",))
