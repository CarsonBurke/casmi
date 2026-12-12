import numpy as np
import pytest

from scripts.discovery import leader_channel as policy
from scripts.discovery.leader_channel_eval import partition


def test_raw_rank_support_and_cross_scorer_positions_are_permutation_invariant():
    columns = [
        np.array(["A", "B", "C", "D"]),
        np.array([False, True, False, True]),
        np.array([2.0, 1.0, -3.0, np.nan]),
        np.array([1.0, 2.0, 43.0, np.inf]),
        np.array([np.inf, 2.0, 3.0, 1.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
    ]
    x = policy.before(*columns)
    assert x.leaders == ((0, 1), (2, 3), (2, 3))
    assert x.release == pytest.approx(0.33596653562888035 - np.log(2) * 0.539728851761548)
    order = [3, 2, 1, 0]
    y = policy.before(*(v[order] for v in columns))
    np.testing.assert_allclose(x.design(), y.design())
    assert x.geometric == pytest.approx(y.geometric)
    with pytest.raises(ValueError):
        policy.before(*[c[[1, 1]] for c in columns])


def test_shift_preserves_all_within_channel_scores_and_head_normalization():
    g = np.arange(84) % 2 == 0
    raw = np.linspace(-30.0, 3.0, len(g))
    model = policy.Allocator(("a",), (1.0, 0.0, 0.25))
    new = model.apply(raw, g, np.array([4.0]))
    assert policy.head_odds(new, g) == pytest.approx(2.0)
    np.testing.assert_allclose(np.diff(new[g]), np.diff(raw[g]))
    assert np.array_equal(new[~g], raw[~g])
    np.testing.assert_array_equal(model.apply(raw, np.zeros_like(g), np.array([4.0])), raw)


def test_policy_can_fit_and_respects_weighted_prevalence():
    z = np.zeros(40)
    y = (np.arange(40) < 20).astype(int)
    x = z[:, None]
    natural = policy.fit(z, x, y, ("x",))
    weighted = policy.fit(z, x, y, ("x",), prevalence=0.15)
    assert natural.odds(0.0, np.array([0.0])) == pytest.approx(0.0)
    assert weighted.odds(0.0, np.array([0.0])) < 0.0
    with pytest.raises(ValueError):
        policy.fit(z, x, np.ones(40), ("x",))


def test_entire_family_removed_even_when_split_between_libraries():
    group = np.array([0, 1, 2, 0, 3])
    library = np.array([1, 1, 1, 2, 2])
    train, held = partition(group, library, np.ones(5, bool), 2, {"train": 2, "test": 2})
    assert train.tolist() == [False, True, True, False, False]
    assert held.tolist() == [False, False, False, True, True]
