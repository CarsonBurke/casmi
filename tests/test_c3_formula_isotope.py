import hashlib

import numpy as np
import polars as pl

from casmi.chem import formula_vector
from casmi.forward.isotopes import C13_DELTA, NUCLIDES
from scripts.editsearch.c3_formula_isotope import FEATURES, _append, _raw_digest, _score, expected, observe


def test_isotope_expectation_includes_cl_and_two_independent_carbon_atoms():
    formula = formula_vector({"C": 2, "Cl": 1})[None, :]
    m1, m2, heavy = expected(formula, True)
    carbon = NUCLIDES["C"][1][1] / NUCLIDES["C"][0][1]
    chlorine = NUCLIDES["Cl"][1][1] / NUCLIDES["Cl"][0][1]
    np.testing.assert_allclose(m1, [2 * carbon])
    np.testing.assert_allclose(m2, [chlorine + carbon**2])
    np.testing.assert_allclose(heavy, [chlorine / (chlorine + carbon**2)])
    in_gap = formula_vector({"C": 1, "N": 1, "Cl": 1})[None, :]
    _, nominal, measured_bands = expected(in_gap, True)
    assert nominal[0] > chlorine
    np.testing.assert_allclose(measured_bands, [1.])


def test_observed_root_m2_requires_resolved_centroids_and_sidebands_can_veto():
    pmz = 300.
    cl_shift = NUCLIDES["Cl"][1][0] - NUCLIDES["Cl"][0][0]
    mass = np.array([pmz, pmz + C13_DELTA, pmz + cl_shift, pmz + 2 * C13_DELTA])
    signal = np.array([100., 10., 30., 2.])
    isotope = observe(mass, signal, pmz, True, pmz)
    np.testing.assert_allclose(isotope[:3], [.10, .32, 30 / 32])
    assert np.isnan(observe(mass, signal, pmz, False, pmz)[2])
    assert np.isnan(observe(mass[:3], signal[:3], pmz, True, pmz)[2])
    contaminated = observe(np.r_[mass, pmz + C13_DELTA + .03], np.r_[signal, 20.], pmz, True, pmz)
    assert np.isnan(contaminated[0])


def test_fragment_positive_sidebands_and_absence_are_missing():
    mono = 150.
    mass = np.array([mono, mono + C13_DELTA])
    signal = np.array([100., 20.])
    envelope = observe(mass, signal, 300., True, 300.)
    assert np.isnan(envelope[:3]).all()
    np.testing.assert_allclose(envelope[-1], .2)
    none = observe(np.r_[mass, mono + C13_DELTA - .03], np.r_[signal, 30.], 300., True, 300.)
    assert np.isnan(none).all()

    formula = np.array([formula_vector({"C": 2}), formula_vector({"C": 20})], dtype=np.float64)
    features = _score(formula, [("[M+H]+", envelope)])
    assert np.isnan(features[:, :7]).all()
    assert features[0, -1] > 0 and features[1, -1] == 0.
    assert np.isnan(_score(formula, [("[M+H]+", none)])).all()


def test_append_preserves_columns_and_hash_reproduces_selected_donor_bytes():
    from casmi.chem import ELEMENTS

    counts = formula_vector({"C": 8, "Cl": 1})
    rows = pl.DataFrame({"qid": [9, 10], **{f"chem_{e}": [n, n] for e, n in zip(ELEMENTS, counts, strict=True)}})
    observations = {9: [("[M+H]+", np.array([.08, .30, .95, np.nan]))]}
    result = _append(rows, observations)
    assert result.select(rows.columns).equals(rows)
    assert result["ms2_iso_precursor_m1_ratio"][0] > 0
    assert result.select(*FEATURES).row(1) == (None,) * len(FEATURES)

    off = np.array([0, 2, 3, 4], dtype=np.int64)
    mass = np.array([110., 120., 130., 140.])
    intensity = np.array([1., 2., 3., 4.], dtype=np.float32)
    selected = pl.DataFrame({"qid": [9, 10]})
    scans = pl.DataFrame({"qid": [9, 10], "spectrum_row": [2, 0]})
    pairs = pl.DataFrame({"spectrum_row": [0, 2], "foreign_row": [1, 0]})
    digest = hashlib.sha256()
    for row, lo, hi in [(0, 0, 2), (1, 2, 3), (2, 3, 4)]:
        digest.update(np.array([row, lo, hi], dtype="<i8").tobytes())
        digest.update(mass[lo:hi].tobytes())
        digest.update(intensity[lo:hi].tobytes())
    assert _raw_digest(selected, scans, pairs, (off, mass, intensity), rows) == hashlib.sha256(
        digest.hexdigest().encode()).hexdigest()
