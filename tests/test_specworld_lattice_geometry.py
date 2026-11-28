from itertools import product

import numpy as np
import pytest

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, formula_vector, parse_formula
from casmi.forward.isotopes import NUCLIDES, isotopologue_reference
from casmi.specworld.lattice_geometry import LatticeGeometry, ion_carriers, ion_count_bounds


def formula(text):
    return formula_vector(parse_formula(text))


def reference_sticks(f, adduct):
    delta, charge, low, high = ion_count_bounds(f, adduct)
    for carrier, (offset, lo, hi) in enumerate(zip(delta, low, high, strict=True)):
        for counts in product(*(range(int(a), int(b) + 1) for a, b in zip(lo, hi, strict=True))):
            ion = np.asarray(counts) + offset
            mono = (ion @ ELEMENT_MASSES - charge * ELECTRON) / abs(charge)
            if mono <= 1.:
                continue
            isotopes = isotopologue_reference(dict(zip(ELEMENTS, ion, strict=True)))
            z = isotopes[:, 0].sum()
            for order, (weight, shift) in enumerate(isotopes):
                if weight > 0.:
                    yield counts, carrier, mono, order, mono + shift / abs(charge), np.log(weight / z)


@pytest.fixture(scope="module")
def geometry():
    g = LatticeGeometry()
    # Keep one-time Numba compile outside the per-test CPU budget.
    g.match(formula("CH"), "[M+H]+", [13.])
    return g


@pytest.mark.parametrize("adduct", ["[M+Na]+", "[M+Cl]-", "[M+CH2O2-H]-", "[2M+2H]2+", "[M-CH3]-"])
def test_matches_exhaustive_neutral_counts_and_orders(geometry, adduct):
    f = formula("C2H4")
    arms = list(reference_sticks(f, adduct))
    peaks = np.array([row[4] + .0018 for row in arms[::7]][::-1] + [243.777, 117.886])
    pmz = 31.
    edges = geometry.match(f, adduct, peaks, pmz)
    expected = {}
    for counts, carrier, mono, order, mz, log_p in arms:
        if mono > pmz + max(geometry.tol_abs, geometry.tol_ppm * pmz * 1e-6):
            continue
        for p, x in enumerate(peaks):
            width = max(geometry.tol_abs, geometry.tol_ppm * x * 1e-6)
            if x - width <= mz <= x + width:
                expected[(counts, carrier, p, order)] = (mz, log_p)
    actual = {
        (tuple(edges.counts[n]), c, p, order): (mz, log_p)
        for n, c, p, order, mz, log_p in zip(
            edges.node, edges.carrier[edges.node], edges.peak, edges.order, edges.mz, edges.log_isotope, strict=True,
        )
    }
    assert len(actual) == len(edges.node)
    assert expected
    assert actual.keys() == expected.keys()
    for key, values in actual.items():
        assert values[0] == pytest.approx(expected[key][0], abs=2e-12, rel=0.)
        assert values[1] == pytest.approx(expected[key][1], abs=5e-7, rel=0.)


def test_resolves_isotope_only_carrier_hit(geometry):
    f = formula("C2H3")
    chloride, q = ion_carriers("[M+Cl]-")
    assert q == -1
    carrier_idx = np.flatnonzero(chloride[:, ELEMENT_INDEX["Cl"]] == 1).item()
    expected = next(row for row in reference_sticks(f, "[M+Cl]-")
                    if row[0] == tuple(f) and row[1] == carrier_idx and row[3] == 2)
    edge = geometry.match(f, "[M+Cl]-", [expected[4]], expected[2])
    use = ((edge.counts[edge.node] == f).all(-1) & (edge.carrier[edge.node] == carrier_idx))
    assert edge.order[use].tolist() == [2]
    assert edge.mz[use][0] - expected[2] == pytest.approx(
        NUCLIDES["Cl"][1][0] - NUCLIDES["Cl"][0][0], abs=1e-3,
    )


def test_mass_search_handles_wide_windows_without_duplicate_edges(geometry):
    f = formula("C2H5")
    g = LatticeGeometry(tol_ppm=0., tol_abs=1.4)
    peak = 14.7
    edges = g.match(f, "[M+H]+", [peak])
    have = [(tuple(edges.counts[n]), edges.carrier[n], o) for n, o in zip(edges.node, edges.order, strict=True)]
    expected = {(v, c, o) for v, c, _, o, m, _ in reference_sticks(f, "[M+H]+") if abs(m - peak) <= 1.4}
    assert len(have) == len(set(have))
    assert set(have) == expected


def test_count_box_has_partial_adduct_and_double_charge_bounds():
    p = formula("CH")
    deltas, q, lo, hi = ion_count_bounds(p, "[2M+2H]2+")
    np.testing.assert_array_equal(hi, np.broadcast_to(2 * p, hi.shape))
    assert q == 2
    assert deltas[:, ELEMENT_INDEX["H"]].tolist() == [2, 0, 1]
    assert not np.any(lo)
    deltas, q, lo, hi = ion_count_bounds(p, "[M+CH2O2-H]-")
    assert q == -1
    assert deltas[0, ELEMENT_INDEX["H"]] == -1
    assert lo[0, ELEMENT_INDEX["H"]] == 1
    assert tuple(formula("O")) in {tuple(row) for row in deltas}
    np.testing.assert_array_equal(hi[0], p)


def test_uncapped_matching_results_can_outgrow_buffer_and_cache(geometry):
    # Many distinguishable paths can contribute to the same observed window.
    p = formula("C3H12N2O2")
    g = LatticeGeometry(tol_ppm=0., tol_abs=55., cache_bytes=0)
    e = g.match(p, "[M+H]+", [55.])
    assert len(e.node) > 1000
    assert not g._cache
    assert len(e.counts) == len(np.unique(np.column_stack((e.counts, e.carrier)), axis=0))
    # Index reuse across hydrogen bounds or adducts cannot change matches.
    small = formula("C3H5N2O2")
    warm = geometry.match(small, "[M+Na]+", [52., 31.])
    cold = LatticeGeometry(cache_bytes=0).match(small, "[M+Na]+", [52., 31.])
    for key, values in vars(warm).items():
        np.testing.assert_array_equal(values, getattr(cold, key))


def test_deprotonated_adduct_still_supports_a_bare_anion(geometry):
    f, fragment = formula("C2H3"), formula("CH3")
    deltas, charge = ion_carriers("[M-H]-", include_partial_carriers=False)
    assert charge == -1
    assert deltas[:, ELEMENT_INDEX["H"]].tolist() == [-1, 0]
    observed = fragment @ ELEMENT_MASSES - charge * ELECTRON
    precursor = f @ ELEMENT_MASSES - ELEMENT_MASSES[ELEMENT_INDEX["H"]] - charge * ELECTRON
    out = geometry.match(f, "[M-H]-", [observed], precursor)
    keep = (out.counts[out.node] == fragment).all(-1) & (out.order == 0)
    assert out.carrier[out.node[keep]].tolist() == [1]
