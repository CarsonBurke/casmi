from types import SimpleNamespace

import numpy as np

from casmi import chem
from scripts.discovery import observed_search_anatomy as audit


def formulas(*names):
    return np.stack([chem.formula_vector(chem.parse_formula(name)) for name in names])


def test_inclusion_is_distinct_from_increased_count():
    a = formulas("C8H12NO", "C6H14", "C7H14N")
    b = formulas("C9H12O", "C6H12", "C8H12")
    x = audit.atom_diff(a, b)
    assert x["strict_counts"].tolist() == [False, True, False]
    assert x["strict_set"].tolist() == [True, False, True]
    assert x["more_heavy"].tolist() == [False, False, False]
    assert x["nitrogen"].tolist() == [1, 0, 1]


def test_original_and_isotope_inference():
    atoms = formulas("C10H14", "C7H8Cl")
    grid = SimpleNamespace(formula=atoms, mass=atoms @ chem.ELEMENT_MASSES)
    name = "[M+H]+"
    pmz = chem.parse_adduct(name).ion_mz(grid.mass)
    pmz[1] += audit.search.isotope.DM_CL37
    batch = SimpleNamespace(
        _vocab=(name,),
        adduct_id=np.array([0, 0]),
        precursor_mz=pmz,
        owner_offsets=np.arange(3),
        owners=np.arange(2),
    )
    result = audit.chemistry_channels(batch, grid, np.arange(2))
    assert result["assignment"].tolist() == [0, 2]
    assert np.allclose(result["best"], 0)
    assert result["charged"][1] > 100


def test_unknown_rows_have_no_assignment():
    r = SimpleNamespace(
        owner=np.array([0, 0, 1, 3, 3]),
        group=np.array([3, 5, 0, 2, 9]),
        probability=np.array([0.5, 0.5, 1.0, 0.25, 0.75]),
        unknown=np.array([False, False, True, False]),
        active=np.ones(5, bool),
    )
    assert audit.leaders(r)[0].tolist() == [0, 2, -1, 4]
    assert audit.positions(r, np.array([5, 0, 8, 2])).tolist() == [1, 2, -1, 3]
