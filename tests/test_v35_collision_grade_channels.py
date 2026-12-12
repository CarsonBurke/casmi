"""A literal queue reference for the observed permutation and its two marginals."""

import numpy as np

from scripts.v34.slate_judge import Slots
from scripts.v35.collision_grade_channels import attribution, permutations


def test_channel_switches_keep_interleaved_formulas_and_unshared_keys_in_place():
    # Group 0 positions 0,2,4,6 carry AA BB. Donor queue 6,2,4,0 gives BABA.
    # Group 1 positions 1,3 have the same channel. 5 has no donor observation.
    # Position 7 belongs to a separate owner with the same formula.
    owner = np.array([0] * 7 + [1])
    generated = np.array([0, 1, 0, 1, 1, 0, 1, 0], bool)
    fid = np.array([0, 1, 0, 1, 0, 0, 0, 0])
    base = np.arange(8, 0, -1, dtype=float)
    donor = np.array([1, 2, 3, 4, 2, np.nan, 4, 10])
    slots = Slots.build(base, owner, np.arange(8), np.isfinite(donor), fid)
    orders = permutations(slots, generated, donor)
    for name, target in dict(
        sequence=[4, 1, 0, 3, 6, 5, 2, 7], within=[2, 3, 0, 1, 6, 5, 4, 7], joint=[6, 3, 2, 1, 4, 5, 0, 7]
    ).items():
        np.testing.assert_array_equal(orders[name][target], base)


def test_no_change_for_empty_or_tied_observations():
    base = np.array([1.0, 1.0, 0.1])
    for use in (np.zeros(3, bool), np.ones(3, bool)):
        slots = Slots.build(base, np.zeros(3), np.arange(3), use, np.zeros(3))
        for scores in permutations(slots, np.array([True, False, True]), np.ones(3)).values():
            np.testing.assert_array_equal(scores, base)


def test_attribution_sums_to_joint_and_shares_interaction():
    a = np.array([1.0, 0.5, 0])
    b = np.array([0.5, 0.5, 0])
    c = np.array([1.0, 1.0, 0])
    d = np.array([0.5, 1.0, 1.0])
    result = {k: x - y for k, (x, y) in attribution(a, b, c, d).items()}
    np.testing.assert_allclose(result["sequence"], [-0.5, 0, 0.5])
    np.testing.assert_allclose(result["within"], [0, 0.5, 0.5])
    np.testing.assert_allclose(sum(result.values()), d - a)
