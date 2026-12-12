from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.inverse import observed_search_lattice as lattice


def run(formulas, name, mz, precursor, intensity=None):
    atom_counts = np.stack([chem.formula_vector(chem.parse_formula(x)) for x in formulas])
    grid = SimpleNamespace(mass=atom_counts @ chem.ELEMENT_MASSES, formula=atom_counts)
    batch = SimpleNamespace(
        _vocab=(name,),
        precursor_mz=np.array([precursor]),
        adduct_id=np.array([0], np.int32),
        owner_offsets=np.array([0, 1]),
        peak_off=np.array([0, len(mz)]),
        mz=np.array(mz),
        intensity=np.ones(len(mz), np.float32) if intensity is None else np.array(intensity, np.float32),
    )
    return lattice.project(batch, grid, np.zeros(len(formulas), np.int64), np.arange(len(formulas)))


@pytest.mark.slow(reason="Compiles and checks the shared subformula kernel")
def test_reachable_products_match_exhaustive():
    name = "[M+H]+"
    carrier = chem.parse_adduct(name)
    formulas = ["C2H6O", "CH2O2", "C2H6O"]
    base = chem.formula_vector(chem.parse_formula(formulas[0]))
    pmz = carrier.ion_mz(float(base @ chem.ELEMENT_MASSES))
    actual = base + chem.formula_vector(dict(carrier.delta))
    lattice_masses = np.array(list(product(*(range(k + 1) for k in actual)))) @ chem.ELEMENT_MASSES
    mz = np.array([18.010001, 29.00218, 31.0, 43.0229, 32.02589, 45.03345, 12.2568, 40.113])
    values, stats = run(formulas, name, mz, pmz)
    u = mz + chem.ELECTRON
    errors = np.abs(u[:, None] - lattice_masses[None, :]).min(1) / (
        lattice.SIGMA_BASE + u * lattice.SIGMA_PPM
    )
    exact = np.where(errors < lattice.WINDOW, 1 / (1 + errors**2), 0)
    assert stats[0] == 7
    assert stats[1] == 3 * len(mz)
    assert exact.max() > 0.3
    assert values[0, 0] == pytest.approx(exact.mean(), abs=1e-8)
    assert np.array_equal(values[0], values[2])
    other, _ = run(formulas[::-1], name, mz, pmz)
    assert np.array_equal(values, other[::-1])


@pytest.mark.parametrize("name", ["[2M+Na]+", "[M+2H]2+", "[M-H]-"])
def test_product_residual_and_multiplicity(name):
    precursor = chem.parse_adduct(name).ion_mz(chem.formula_mass(chem.parse_formula("C7H12O3")))
    s = 1 if name.endswith("+") else -1
    product_mz = chem.formula_mass(chem.parse_formula("C3H5O")) - s * chem.ELECTRON
    x, _ = run(["C7H12O3"], name, [product_mz], precursor)
    assert x[0, 0] >= 0.49999
    assert x[0, 4] == pytest.approx(x[0, 0])
    assert x[0, 7] == pytest.approx(x[0, 0])
    assert x[0, 5] == pytest.approx(x[0, 0])


def test_common_calibration_changes_neutral_residual():
    name = "[M+H]+"
    precursor = chem.parse_adduct(name).ion_mz(chem.formula_mass(chem.parse_formula("C8H11NO2")))
    daughter = chem.parse_adduct(name).ion_mz(chem.formula_mass(chem.parse_formula("C5H7N")))
    x, _ = run(["C8H11NO2"], name, [daughter * 1.000006], precursor * 1.000006)
    assert x[0, 4] > x[0, 1]
    y, _ = run(["C8H11NO2"], name, [daughter + 0.001], precursor + 0.001)
    assert y[0, 5] > y[0, 1]
