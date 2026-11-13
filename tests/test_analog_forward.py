import numpy as np
import polars as pl

from casmi.studies.analog_forward import (
    COLUMNS,
    H,
    diagnostics,
    molecule,
    overlap,
    peak_matches,
    score_query,
    transfer,
)


def test_isomeric_analog_retained_and_structural_fragment_discriminates():
    analog = molecule("CCCO", 2)
    same = molecule("CCCO", 1)
    isomer = molecule("CC(O)C", 1)
    # Cleaving the terminal OH yields a C3H7 fragment in propanol, but C3H7
    # environments around its attachment distinguish the branched isomer.
    mass = 43.05477522449
    peaks = np.array([[mass + H, 1.0]])
    offsets, matches = peak_matches(analog, peaks, analog[0] + H)
    assert len(matches)
    a = transfer(same, analog, offsets, matches)
    b = transfer(isomer, analog, offsets, matches)
    assert a.max() == 1.0
    assert a.max() > b.max()
    _, values, info = score_query((7, [("CCCO", analog[0]), ("CC(O)C", analog[0])],
                                  [(peaks, analog[0] + H, 1)],
                                  [("CCCO", 0.8, peaks, analog[0] + H, 1)]))
    assert info["isomer_analogs"] == 1
    assert info["usable"]
    assert np.isfinite(values).all()
    assert values[0, 0] > values[1, 0]


def test_subgraph_overlap_uses_fragment_membership_and_complement():
    a = molecule("CCCO", 1)
    carbon = np.flatnonzero(np.isclose(a[4], 43.05477522449))[0]
    oxygen = np.flatnonzero(np.isclose(a[4], 17.00273965163))[0]
    assert overlap(a, a[5][carbon], a, a[5][carbon]) == 1.0
    assert overlap(a, a[5][carbon], a, a[5][oxygen]) == 0.0
    assert overlap(a, a[5][carbon], a, a[5][carbon], True) == 1.0


def test_no_analogs_produces_query_neutral_finite_zeros():
    _, values, info = score_query((1, [("CCCO", 60.0), ("CC(O)C", 60.0)], [], []))
    np.testing.assert_array_equal(values, np.zeros((2, 3)))
    assert not info["usable"]


def test_fragment_alignment_breaks_equal_global_environment_multisets():
    # Moving an internal alcohol far from the chain ends and the amine leaves
    # both global radius-1/2 multisets identical. Their cleavage products differ.
    a = molecule("CCCCCC(O)CCCCCC(N)CCCCCC", 2)
    same = molecule("CCCCCC(O)CCCCCC(N)CCCCCC", 1)
    rival = molecule("CCCCCCC(O)CCCCC(N)CCCCCC", 1)
    np.testing.assert_allclose(a[0], rival[0])
    for radius in (0, 1):
        np.testing.assert_array_equal(np.sort(a[2][radius]), np.sort(rival[2][radius]))
    peaks = np.column_stack((a[4] + H, np.ones(len(a[4]))))
    offsets, matches = peak_matches(a, peaks, a[0] + H)
    direct = transfer(same, a, offsets, matches)
    shifted = transfer(rival, a, offsets, matches)
    assert np.max(direct - shifted) > 0.5


def test_relative_peak_weights_change_likelihood():
    a = molecule("CCCO", 1)
    peaks = np.array([[43.05477522449 + H, 0.9], [31.01838971626 + H, 0.1]])
    def run(weights):
        q = peaks.copy()
        q[:, 1] = weights
        return score_query((1, [("CCCO", a[0])], [(q, a[0] + H, 1)],
                            [("CCCO", 0.9, peaks, a[0] + H, 1)]))[1][0, 0]
    assert run([0.9, 0.1]) > run([0.1, 0.9])


def test_diagnostics_preserves_tie_expectation_and_analog_denominator():
    short = pl.DataFrame({"qid": [1, 1, 2, 2], "ik14": ["a", "b", "c", "d"],
                          "formula": ["C3H8O"] * 4, "is_true": [True, False, True, False],
                          "rank_score": [0.0, 1.0, 0.0, 1.0]})
    extra = short.select("qid", "ik14").with_columns([pl.Series(c, [1.0, 0.0, 0.0, 0.0]) for c in COLUMNS])
    query = pl.DataFrame({"qid": [1, 2], "pool": ["np", "pub"], "cls": ["C1", "C3"]})
    result = diagnostics(short.cast({"qid": pl.UInt32}), extra.cast({"qid": pl.UInt32}),
                         query.cast({"qid": pl.UInt32}), {1})
    assert all(r["n"] == 2 and r["rr25"] == 0.875 and r["tie"] == 0.5 for r in result["all"])
    assert all(r["n"] == 1 and r["rr25"] == 1.0 and r["tie"] == 0 for r in result["usable_analogs"])
