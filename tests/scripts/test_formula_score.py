import numpy as np
import polars as pl

from casmi.chem import ELECTRON, ELEMENT_MASSES, formula_mass, formula_vector, parse_adduct, parse_formula
from casmi.generate.formula_score import N_FEATURES, NOMINAL, _ion_geometry, ion_channels, spectral_scores
from scripts.editsearch.c3_formula_rank import ARMS, _rank_members, assign_foreign


def test_fragments_and_complements_use_the_correct_carrier_balance():
    def vec(name):
        return formula_vector(parse_formula(name)).astype(np.int64)

    # A dehydrated precursor ion has already lost an oxygen. The C2H5O
    # protonated peak can fit the bare formula but cannot arise from C4H8O-H2O.
    charge, precursor, carriers = ion_channels("[M-H2O+H]+")
    mz = parse_adduct("[M+H]+").ion_mz(formula_mass(parse_formula("C2H4O")))
    formulas = np.stack([vec("C4H8O"), vec("C4H8O2")])
    groups = (np.array([0, 3]), np.array([0, 1, 2]), np.array([0, 1]), np.array([charge]),
              np.stack([precursor]), np.pad(carriers[None], ((0, 0), (0, 1), (0, 0))), np.array([1]))
    result = spectral_scores(formulas, np.array([0, 0]), np.array([0, 1]), *groups,
                             np.array([[mz], [mz], [mz + 0.2]]), np.ones((3, 1)), np.ones(3, dtype=np.int64))
    assert np.all(result[:, 0] == 1)
    assert result[1, 2] > result[0, 2]
    assert result[1, 3] > result[1, 4]
    no_links = np.full((3, 1, 2), -1, dtype=np.int16)
    loss = spectral_scores(formulas, np.array([0, 0]), np.array([0, 1]), *groups,
                           np.array([[mz], [mz], [mz + 0.2]]), np.ones((3, 1)), np.ones(3, dtype=np.int64),
                           no_links, no_links)
    np.testing.assert_array_equal(loss[:, :5], result)
    np.testing.assert_array_equal(loss[:, 5:], result[:, 2:])
    detailed = spectral_scores(formulas, np.array([0, 0]), np.array([0, 1]), *groups,
                               np.array([[mz], [mz], [mz + 0.2]]), np.ones((3, 1)), np.ones(3, dtype=np.int64),
                               no_links, no_links, True)
    np.testing.assert_array_equal(detailed[:, :8], loss)
    assert detailed.shape == (2, 8 + 3 * N_FEATURES)
    assert detailed[1, 8 + N_FEATURES + 3] > detailed[1, 8 + 2 * N_FEATURES + 3]
    observed, shift = 90., .001
    scale = 1 + shift / (observed + precursor @ ELEMENT_MASSES - charge * ELECTRON)
    calibrated = spectral_scores(formulas, np.array([0, 0]), np.array([0, 1]), *groups,
                                 np.array([[mz], [mz], [mz + 0.2]]) / scale, np.ones((3, 1)),
                                 np.ones(3, dtype=np.int64), no_links, no_links, True,
                                 np.array([[observed, shift], [observed, shift]]))
    np.testing.assert_allclose(calibrated, detailed, rtol=1e-8, atol=1e-8)


def test_foreign_assignment_respects_guard_and_distance():
    masses = np.array([50., 50.3, 50.4, 100.])
    allowed = ~np.eye(4, dtype=bool)
    allowed[0, 1] = allowed[1, 0] = False
    selected, donors = assign_foreign(masses, allowed)
    assert len(selected) == len(set(donors.tolist())) == 2
    assert np.all(allowed[selected, donors])
    assert 3 not in selected and 3 not in donors


def test_deprotonated_nominal_density_includes_signed_hydrogen_delta():
    formula = formula_vector(parse_formula("CH4")).astype(np.int64)
    _, precursor, carriers = ion_channels("[M-H]-")
    digits = np.array([[0], [1]], dtype=np.int16)
    raw, compatible, nominal, density = _ion_geometry(formula, np.array([0]), digits, precursor, carriers[0])
    assert nominal[1] + raw[1, 1] == np.sum((formula + carriers[0]) * NOMINAL) == 15
    assert density[:, -1].tolist() == [0, 0]
    for lane, intervals in enumerate((raw, compatible)):
        for row, (lo, hi) in enumerate(intervals):
            assert (density[lane, nominal[row] + lo : nominal[row] + hi + 1] > 0).all()


def test_arm_roster_is_identical_and_precursor_tie_uses_mass_error():
    formulas = pl.DataFrame({"qid": [1, 1], "formula": ["C2H4", "C2H6"], "abs_ppm": [2.5, 1.5]})
    rank = _rank_members(formulas, np.array([[1., 2, 2, 2, -2], [0., -2, -2, -2, 2]]))
    tops = dict(rank.filter(rank=1).select("arm", "formula").iter_rows())
    assert set(tops) == set(ARMS)
    assert tops["precursor"] == tops["perm"] == "C2H6"
    assert tops["raw"] == tops["right"] == "C2H4"
