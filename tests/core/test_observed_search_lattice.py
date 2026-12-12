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


def test_modular_lookup_and_exact_carbon_bounds():
    # Shift across both sides of 12 and exercise >128 H.
    h = 180
    c = 38
    atom_masses = np.array([0.0001, 11.99997, 13.997, 23.999, 35.9968, 147.003])
    p = np.arange(13)
    values = np.r_[
        12.0 + np.array([-0.001, 0.0, 0.001]),
        (p * 11) * lattice.H + p * 12 + 13.998,
        125 * lattice.H + 32 * 12 + 11.99983,
        179 * lattice.H + 38 * 12 + 35.9968,
    ]
    sigma = lattice.SIGMA_BASE + values * lattice.SIGMA_PPM
    masses = np.column_stack([values, 1 / sigma, np.ones_like(values)])
    index = lattice._hydrogen(masses, np.arange(len(masses)), h)
    records = np.empty((4096, 5), np.float64)
    cg, hg = np.indices((c + 1, h + 1))
    for x in atom_masses:
        count = lattice._events(index, masses, c, x, 0, records, 0)
        exact = (values[:, None, None] - x) - (12 * cg + lattice.H * hg)[None]
        hits = np.argwhere(abs(exact) <= lattice.WINDOW * sigma[:, None, None])
        assert count == len(hits)
        assert sorted(tuple(row[:3]) for row in records[:count]) == sorted(map(tuple, hits))


@pytest.mark.parametrize(
    "element,shift",
    [("Cl", lattice.iso.DM_CL37), ("Br", lattice.iso.DM_BR81), ("S", lattice.iso.DM_S34)],
)
def test_isotope_selection_conserves_heavy_atom(element, shift):
    carrier = chem.parse_adduct("[M+H]+")
    formula = "C7H7" + element
    precursor = carrier.ion_mz(chem.formula_mass(chem.parse_formula(formula))) + shift
    daughter = carrier.ion_mz(chem.formula_mass(chem.parse_formula("CH3" + element)))
    ordinary, _ = run([formula], carrier.name, [daughter], precursor)
    retained, _ = run([formula], carrier.name, [daughter + shift], precursor)
    lost, _ = run([formula], carrier.name, [chem.formula_mass({"C": 1, "H": 3}) - chem.ELECTRON], precursor)
    assert ordinary[0, 0] < 0.1
    assert retained[0, 0] > 0.99
    assert lost[0, 0] > 0.99


def test_dual_carbon_isotope_can_split():
    carrier = chem.parse_adduct("[M+H]+")
    formula = "C2H6O"
    precursor = carrier.ion_mz(chem.formula_mass(chem.parse_formula(formula))) + lattice.iso.DM_C13_2
    product = carrier.ion_mz(chem.formula_mass(chem.parse_formula("CH2O")))
    values, _ = run([formula], carrier.name, [product + lattice.iso.DM_C13], precursor)
    absent, _ = run([formula], carrier.name, [product], precursor)
    assert values[0, 0] > 0.99 and absent[0, 0] < 0.1
