from types import SimpleNamespace

import numpy as np
import pytest

from casmi.chem import parse_adduct
from casmi.forward.data import I_H, I_O, item_table
from scripts.compset_align.geometry import IonLattice, PeakAxis, TwoCut, neutral_formula_mass, precursor_residual
from scripts.frontier_autopsy.physics import _support
from scripts.multistep_tic.support import Ion


def _scan(mz, precursor=140., name="[M+H]+", charge=1, keep=None):
    return SimpleNamespace(mz=np.asarray(mz), precursor=precursor, ion=Ion(charge, None, 0, name, None),
                           keep=np.ones(len(mz), bool) if keep is None else np.asarray(keep, bool))


def test_native_ion_grammar_and_minimum_depth():
    f = np.zeros((3, 16), np.int16)
    f[:, I_H] = [5, 8, 3]
    f[:, I_O] = [1, 2, 0]
    mass = np.array([80., 100., 124.])
    record = SimpleNamespace(formulas=f, formula_mass=mass,
                             frag_cuts=np.array([3, 2, 1, 3, 2], np.int8),
                             frag_formula=np.array([0, 0, 0, 1, 2], np.int32))
    two = TwoCut.from_record(record)
    np.testing.assert_array_equal(two.mass, [80., 124.])
    np.testing.assert_array_equal(two.depth, [1, 2])
    ion = Ion(1, 22.98, 0, "[M+Na]+", None)
    compat, support = item_table(mass[[0, 2]], f[[0, 2], I_H], f[[0, 2], I_O], 1, 22.98, 0, 2)
    padded = two.ions(ion, metadata=True)
    np.testing.assert_array_equal(two.ions(ion).mz, np.unique(compat[support]))
    np.testing.assert_array_equal(padded.mz, np.unique(compat[support]))
    zero_shift = compat[0, 18]
    ix = int(np.searchsorted(padded.mz, zero_shift))
    assert padded.depth[ix] == 1
    assert padded.h_shift[ix] == 0


def test_signed_errors_and_support_match_existing_cap():
    scan = _scan([29.998, 59.9999, 80.0001, 100.004, 104., 109.999])
    scan.keep = np.array([True, True, True, True, False, True])
    scan.precursor = 110.
    products = IonLattice(np.array([30., 60., 80., 100., 110.0034]))
    axis = PeakAxis.from_scan(scan)
    got = axis.measure(products)
    assert got.precursor_ppm is None
    np.testing.assert_array_equal(got.raw_match, _support(products.mz, axis.mz, 110., 30., .003))
    np.testing.assert_allclose(got.raw_da[:3], [-.002, -.0001, .0001], atol=1.e-12)
    np.testing.assert_allclose(got.raw_ppm[:3], [-.002 / 30 * 1.e6, -.0001 / 60 * 1.e6, .0001 / 80 * 1.e6])
    assert np.isnan(got.raw_ppm[-2:]).all()


def test_group_hypothesis_anchors_and_rejects_incompatible_scans():
    neutral = neutral_formula_mass("C6H12O6")
    ion = "[M+H-H2O]+"
    precursor = parse_adduct(ion).ion_mz(neutral)
    shift = 1 + 6.e-6
    scan = _scan(np.array([99., 140.]) * shift, precursor=precursor * shift, name=ion)
    fix = PeakAxis.from_scan(scan, neutral)
    observed = fix.measure(IonLattice(np.array([99., 140.])))
    assert observed.precursor_ppm == pytest.approx(6.)
    np.testing.assert_allclose(observed.raw_ppm, [6., 6.], atol=1.e-8)
    np.testing.assert_allclose(observed.corrected_ppm, [0., 0.], atol=1.e-8)
    assert precursor_residual(scan, neutral + .1) is None
    assert precursor_residual(scan, None) is None
    scan.ion = Ion(1, None, 0, "[2M+H]+", None)
    assert precursor_residual(scan, neutral / 2) is None
