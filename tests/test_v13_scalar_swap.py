"""Representative fixtures for literal scalar/v13 substitutions."""

import numpy as np

from scripts.discovery import v13_scalar_swap as swap


def test_unseen_and_ineligible_slots_are_invariant():
    base = list("axybz")
    donor = list("byqxa")
    groups = dict(a=2, x=3, y=2, b=3, z=3)
    member = np.array([True, False, True, False, True])
    features = np.tile(np.array([2, 3, 4, 1, 0], float)[:, None], (1, len(swap.ARM)))
    features[1] = np.nan
    out = dict(zip(swap.ALL, swap.exchange(base, donor, groups, member, features), strict=True))
    assert out["final"] == list("byxaz")
    assert out["formula"] == list("ybaxz")
    assert out["members"] == list("bxyaz")
    assert out["reverse"] == list("axqyb")
    assert out["ensemble"] == list("bxyaz")
    for policy in swap.FWD:
        assert out[policy][4] == "z"
    for policy in swap.BACK:
        assert out[policy][2] == "q"


def test_empty_and_tied():
    order = list("zyxba")
    assert swap.replace(order, dict(x=2, z=2, a=2)) == order
    for output in swap.exchange([], [], {}, np.zeros(0, bool), np.zeros((0, len(swap.ARM)))):
        assert output == []
