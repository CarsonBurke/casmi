from itertools import product

import polars as pl

from casmi.chem import formula_mass, hill
from casmi.generate.formula import Decomposer
from scripts.editsearch.c3_formula_decomposition import SCHEMA, _alternatives


def test_decomposition_matches_small_brute_force_menu():
    lookup = Decomposer((4, 1, 2, 1, 1), (1, 1, 0, 0))
    reference = {}
    for c, n, o, p, s, x in product(range(1, 5), range(2), range(3), range(2), range(2), (None, "F", "Cl")):
        h_limit = 2 + 2 * c + n + 3 * p + 4 * s - bool(x)
        for h in range(h_limit % 2, h_limit + 1, 2):
            counts = dict(C=c, H=h, N=n, O=o, P=p, S=s)
            if x:
                counts[x] = 1
            reference[hill(counts)] = formula_mass(counts)

    for center in (12., 23.998, 27.014, 71.004, 104.031, 127.951, 180.):
        actual = dict(lookup.interval(center, .10))
        assert actual.keys() == {formula for formula, mass in reference.items() if abs(mass - center) <= .10}
        assert all(abs(mass - reference[formula]) < 1e-10 for formula, mass in actual.items())

    center = formula_mass({"C": 4, "H": 11, "P": 1, "S": 1})
    assert "C4H11PS" in dict(lookup.interval(center, 1e-8))
    methane = formula_mass({"C": 1, "H": 4})
    assert lookup.interval(methane, 0.) == [("CH4", methane)]
    edge = methane + .04
    assert "CH4" in dict(lookup.interval(edge, edge - methane))


def test_interleave_preserves_guarded_top_and_deduplicates_formula():
    guarded = pl.DataFrame([(1, "C2H4", 1, 28.), (1, "CH2N", 2, 28.001)], schema=SCHEMA, orient="row")
    guarded = guarded.with_columns(query_mass=pl.lit(28.))
    open_rows = pl.DataFrame([(1, "C2H4", 1, 28.), (1, "CO", 2, 28.), (1, "CH2N", 3, 28.)],
                             schema=SCHEMA, orient="row")
    actual = _alternatives(guarded, open_rows, 10).filter(arm="interleaved")
    assert actual.select("formula", "rank").rows() == [("C2H4", 1), ("CO", 2), ("CH2N", 3)]
