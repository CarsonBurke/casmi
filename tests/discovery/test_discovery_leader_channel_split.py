import numpy as np
import pytest

from scripts.discovery import leader_channel_split as split


def test_same_support_compresses_both_issuers_before_cutoff():
    modern = [f"x{i}" for i in range(28)] + ["a", "b", "c"]
    historical = ["z", "c", "a"]
    a, b = split.common_orders(modern, historical)
    assert a == ["a", "c"]
    assert b == ["c", "a"]
    assert split.legacy.rr25(modern, "a") == 0
    assert split.legacy.rr25(a, "a") == 1
    assert split.legacy.rr25(b, "a") == 0.5
    assert split.common_orders(modern, ["z"]) == ([], [])
    with pytest.raises(ValueError, match="duplicate"):
        split.common_orders(modern, ["a", "a"])


def test_cohort_split_checks_independent_tape_and_excludes_covered_members():
    masks = {k: np.array([False, True, True]) for k in ("c3", "v13_C3")}
    masks["v13_C1C2"] = ~masks["c3"]
    masks["e180"] = np.array([True, False, True])
    pools = np.array(["e180", "np", "e180"])
    cells = split.cohorts(masks, pools)
    assert cells["np97"].tolist() == [False, True, False]
    assert cells["env141"].tolist() == [False, False, True]
    with pytest.raises(ValueError, match="changed"):
        split.cohorts(masks, np.array(["e180", "e180", "np"]))


def test_frozen_adjustment_uses_each_held_models_own_coefficients():
    source = np.array([0, 1, 0])
    odds = np.array([0.1, -0.5, -1.0])
    x = np.array([[1.0], [0.0], [0.5]])
    fit = {str(i): {"weights": {"arm": {"names": ["x"], "coef": [i, 2 - i, 1]}}} for i in (0, 1)}
    shift = split.replay_adjustment(source, odds, fit, "arm", (("x",), x, None))
    np.testing.assert_allclose(shift, [1.1, 1.0, -0.5])
    with pytest.raises(ValueError, match="columns"):
        split.replay_adjustment(source, odds, fit, "arm", (("y",), x, None))
