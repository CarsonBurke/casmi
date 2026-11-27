import numpy as np

from casmi.analog_ctx.alignment import FragmentIndex, exclusive_pairs
from casmi.chem import parse_adduct
from scripts.modifinder_align.peaks import peak_votes, touch_chance


def test_reciprocal_exclusivity_drops_cross_channel_aliases():
    q, r, shifted = exclusive_pairs(np.array([60., 90., 160., 170.]), np.array([60., 80., 90., 160.]), 10., .015)
    np.testing.assert_array_equal(q, [0])
    np.testing.assert_array_equal(r, [0])
    assert not shifted.any()


def test_signed_votes_prefer_the_edit_touched_by_shift_only():
    ref = np.array([[80., .25], [100., .25], [120., .25], [140., .25]])
    query = np.array([[80., .25], [100., .25], [134., .25], [154., .25]])
    masses = np.array([parse_adduct("[M+H]+").neutral_mass(mz) for mz in ref[:, 0]])
    order = np.arange(4)
    index = FragmentIndex(np.zeros((4, 1)), masses, order, masses, np.arange(5), order,
                          np.array([0b110, 0b010, 0b001, 0b101], dtype=np.uint64), np.zeros(4, dtype=np.uint64))
    votes = peak_votes(query, ref, 14., "[M+H]+", index, 3)
    assert votes.counts == votes.matched == (2, 2)
    assert abs(votes.score((1 << 0,)) - .5) < 1.e-9
    assert abs(votes.score((1 << 1,)) + .5) < 1.e-9
    assert touch_chance(4, 2, 2) == 5 / 6
