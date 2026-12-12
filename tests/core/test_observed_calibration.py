from types import SimpleNamespace

import numpy as np
import pytest

from casmi.core import chem
from casmi.models.inverse import observed_calibration as cal


def formula(text):
    return chem.formula_vector(chem.parse_formula(text))


def refs(sides):
    atoms = np.array([formula(x) for k, x in sides], np.uint8)
    mass = atoms.astype(np.float64) @ chem.ELEMENT_MASSES
    kind = np.array([k for k, x in sides], np.uint8)
    order = np.lexsort((mass, kind))
    depth = np.full((len(atoms), 5), 625)
    depth[:, 2] = 0
    return cal.references(dict(formula=atoms[order], mass=mass[order], kind=kind[order], support=depth))


def fixture(sign=1, iso=False):
    product = "C5H9O" if sign > 0 else "C5H7O"
    loss = "C3H4O2"
    if iso:
        product = "C5H8OCl"
    precursor = "C8H11O3Cl" if iso else "C8H12O3"
    kind = int(sign == 1)
    ref = refs([(kind, product), (kind + 2, loss)])
    carrier = "[M+H]+" if sign == 1 else "[M-H]-"
    grid = SimpleNamespace(formula=np.array([formula(precursor)]))
    grid.mass = grid.formula @ chem.ELEMENT_MASSES
    pmz = chem.parse_adduct(carrier).ion_mz(grid.mass[0])
    product_mz = formula(product) @ chem.ELEMENT_MASSES - sign * chem.ELECTRON
    if iso:
        pmz += cal.base.iso.DM_CL37
        product_mz += cal.base.iso.DM_CL37
    batch = SimpleNamespace(
        owners=np.array([0]),
        owner_offsets=np.array([0, 1]),
        adduct_id=np.array([0]),
        precursor_mz=np.array([pmz]),
        peak_off=np.array([0, 2]),
        mz=np.array([product_mz, pmz]),
        intensity=np.ones(2),
        _vocab=(carrier,),
    )
    return batch, grid, ref


@pytest.mark.slow(reason="Compile the full calibrated ion path")
@pytest.mark.parametrize("sign,iso", [(1, False), (-1, False), (1, True)])
def test_exact_closure_and_donor_exclusions(sign, iso):
    batch, grid, ref = fixture(sign, iso)
    values, diag = cal.project(batch, grid, [1], np.array([0]), ref)
    assert abs(diag[0, 0]) < 1e-10
    assert values[0, 0, 13] > 0.85
    assert np.allclose(values[0], values[1])
    excluded, _ = cal.project(batch, grid, [1], np.array([0]), ref, fold=[2])
    assert np.all(excluded[0, 0, 9:] == 0)
    if iso:
        batch.mz[0] -= cal.base.iso.DM_CL37
        lost, _ = cal.project(batch, grid, [1], np.array([0]), ref)
        assert lost[0, 0, 13] == 0


def test_shared_shift_moves_both_candidates_and_is_reversible():
    batch, grid, ref = fixture()
    batch.mz[0] += 0.00024
    batch.mz[1] += 0.00032
    batch.precursor_mz += 0.00032
    values, diag = cal.project(batch, grid, [1], np.array([0]), ref)
    assert diag[0, 0] > 0
    assert values[0, 0, 5] > 0 > values[1, 0, 5]
    assert values[0, 0, 13] > values[1, 0, 13] > 0
    perturbed = SimpleNamespace(formula=np.array([formula("C7H12O3N")]), mass=grid.mass)
    other, diag2 = cal.project(batch, perturbed, [1], np.array([0]), ref)
    assert np.array_equal(diag, diag2)
    assert other[0, 0, 13] == 0
    assert other[0, 0, 9] > 0 and other[0, 0, 10] > 0


def test_drift_with_no_support_and_empty_menu():
    batch, grid, ref = fixture()
    batch.mz[0] = batch.precursor_mz[0] - 0.4
    out, diag = cal.project(batch, grid, [0], np.array([], int), ref)
    assert np.all(diag[0, [0, 2, 3]] == 0) and diag[0, 1] > 0
    assert out.shape == (2, 0, cal.WIDTH)


def test_atom_guards_and_exact_complements():
    a = np.arange(16).reshape(1, 16) * 220
    vectors = np.r_[a, a + 1, np.zeros_like(a)]
    packed, _ = cal._words(vectors)
    assert cal._fits(packed, 0, packed, 0)
    assert not cal._fits(packed, 0, packed, 1)
    assert cal._fits(packed, 1, packed, 0)
    assert cal._equal(packed, 1, packed, 1, 2)
    assert not cal._equal(packed, 1, packed, 0, 2)
