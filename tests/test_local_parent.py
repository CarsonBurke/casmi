from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.inverse import local_parent as parent
from casmi.inverse import observed_search as search


def formula(word):
    return chem.formula_vector(chem.parse_formula(word)).astype(np.int16)


def fixture():
    # Independent formulas sharing a mass-delta witness, plus a non-representative tail.
    compounds = np.stack([formula("C4H8"), formula("C4H10"), formula("C5H10")])
    return search.Inventory(
        compounds @ chem.ELEMENT_MASSES, compounds, np.array([0, 3, 7, 8]), np.array([2, 3, 1])
    )


def observed(adduct, mass, count=1):
    return SimpleNamespace(
        _vocab=(adduct,),
        adduct_id=np.zeros(count, np.int32),
        precursor_mz=np.full(count, chem.parse_adduct(adduct).ion_mz(mass)),
        owner_offsets=np.array([0, count]),
    )


@pytest.mark.parametrize("carrier", ["[M+H]+", "[M-H]-", "[2M+H]+", "[M+2H]2+"])
def test_absent_target_has_physical_witness_and_does_not_duplicate(carrier):
    grid = fixture()
    index = parent.inventory(grid, np.arange(8), np.array([1, 4]))
    assert index.sid.tolist() == [0, 3, 5, 7]
    wanted = formula("C5H12")
    batch = observed(carrier, wanted @ chem.ELEMENT_MASSES, 3)
    routes = list(parent.routes(grid, index, np.array([0, 3, 0]), batch, depth=1))
    assert len(routes) == 1
    rows = routes[0]
    assert rows.owner.tolist() == [1]
    assert np.array_equal(rows.formula[0], wanted)
    assert set(rows.parent) == {1, 2}
    assert not np.any(rows.branch)
    assert rows.costs.sum() == 3
    for p, delta in zip(rows.parent, rows.shift, strict=True):
        assert np.array_equal(grid.formula[p] + parent.DELTA[delta], wanted)
    one = observed(carrier, wanted @ chem.ELEMENT_MASSES)
    again = next(parent.routes(grid, index, np.array([1]), one, depth=1))
    assert np.array_equal(again.evidence, rows.evidence)


def test_full_mask_unrecognized_and_no_matching_window():
    grid = fixture()
    index = parent.inventory(grid, np.arange(8), np.arange(8))
    assert not len(index.sid) and index.off.tolist() == [0]
    assert not list(parent.routes(grid, index, np.array([0]), None))
    index = parent.inventory(grid, np.arange(8), np.array([3]))
    rows = next(parent.routes(grid, index, np.array([1]), observed("[M-H]-", 2000.0)))
    assert not len(rows.owner) and not len(rows.branch)
    with pytest.raises(ValueError, match="raw owner mismatch"):
        list(parent.routes(grid, index, np.array([2]), observed("[M-H]-", 2000.0)))


def test_all_rules_share_unambiguous_shift():
    law = parent.law
    for i, rules in enumerate(parent.RULES):
        assert len(rules) and (law.DELTA[rules] == parent.DELTA[i]).all()
        np.testing.assert_allclose(law.MASS[rules], parent.SHIFT[i])
