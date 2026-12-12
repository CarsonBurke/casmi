from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v35 import pooled_terms as terms
from scripts.v35 import pooled_terms_read as support


def test_pivotal_credit_matches_all_orders_including_suppression_and_exact_ties():
    changes = np.array([[2.0, 2.0, -2.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
    start = np.array([-1.0, -1.0])
    expected = np.zeros_like(changes)
    for order in permutations(range(4)):
        a = start.copy()
        for j in order:
            b = a + changes[:, j]
            expected[:, j] += ((b > 0).astype(float) - (a > 0)) / 24.0
            a = b
    got = terms.pivot(start, changes)
    np.testing.assert_allclose(got, expected)
    assert got[0, 2] < 0
    with pytest.raises(ValueError, match="strict"):
        terms.pivot(start, np.zeros_like(changes))


def test_direct_and_physical_terms_close_only_with_normalization():
    # C×G is a joint -4 logit contribution. The two order-averaged effects
    # are -2 each. Shared spectral evidence suppresses the raw effect.
    mask = np.arange(16)
    corners = np.where((mask & 3) == 3, -4.0, 0.0)[:, None] + 2.0
    direct = np.zeros((1, 16))
    direct[0, [0, 3, 6, 13]] = [-4.0, 1.0, 0.5, 0.5]
    physical = dict(raw=np.array([4.0]), shared=np.array([2.0]), conditional=np.array([3.0]))
    args = direct, np.zeros(1), corners, physical, np.array([0.75]), np.array([-2.0])
    original, shift, influence = terms.explain(*args, np.array([1.25]))
    assert original["C"][0] == pytest.approx(-2.0) and original["G"][0] == pytest.approx(-2.0)
    assert shift["raw"][0] == 2.0 and shift["shared_correction"][0] == -1.0
    assert shift["formula_normalization"][0] == 0.75
    np.testing.assert_allclose(sum(influence.values()), 1.0)
    with pytest.raises(AssertionError):
        terms.explain(*args, np.array([0.5]))


def test_search_active_subset_uses_global_slot_indices():
    class FakeSearch:
        start = np.array([0, 2, 5, 9, 11])

        def issue(self, active, raw):
            # Owners 1 and 3 cover 3 then 2 slots, including a writer-only key.
            np.testing.assert_array_equal(active, [1, 3])
            scores = np.array([[np.zeros(5), np.array([raw[0], -2.0, 0.0, -1.0, raw[1]])]])
            return None, np.array([0, 3]), scores

    parts = {k: np.array([1.0, 2.0]) for k in ("C", "G", "H", "L", "c1")}
    got = terms.corner_margins(FakeSearch(), parts, np.array([1, 3]), np.array([2, 9]), np.array([4, 10]))
    np.testing.assert_array_equal(got[[0, 15]], [[-1.0, 3.0], [-5.0, 11.0]])


def test_support_counts_require_both_owner_and_endpoint_and_nonempty_sources():
    c = SimpleNamespace(
        start=np.array([0, 2]), owner=np.array([0, 0, 1]), generated=np.array([False, True, True])
    )
    masks = dict(
        forward_owner=np.array([True, True]),
        forward_endpoint=np.array([True, False, True]),
        response_owner=np.array([True, False]),
        response_endpoint=np.ones(3, bool),
    )
    gates = dict(
        technical=np.ones(3, bool), strict=np.array([True, False, False]), unseen_formula=np.zeros(3, bool)
    )
    clean = support.clean_masks(c, masks, gates)
    counts = support.coverage(c, np.array([0, 1, 2]), clean)
    assert counts["generated"]["forward"]["eligible_slots"] == 1
    assert counts["generated"]["strict"]["eligible_slots"] == 0
    assert counts["catalogue"]["strict"]["all_source_slots_eligible"] == 1
    assert counts["catalogue/writer_only"]["strict"]["all_source_slots_eligible"] == 0
    with pytest.raises(ValueError, match="strict"):
        support.clean_masks(c, masks, {**gates, "strict": np.ones(3, bool)})


def test_alternative_uses_matched_incumbent_and_tracks_third_candidate():
    decisions = dict(direct=[1.0], pool=[0.5], direct_clear=[0.25], clear_pool=[0.5])
    winners = dict(direct=[1], pool=[2], direct_clear=[3], clear_pool=[3])
    row = terms.alternatives(0, 1, 2, decisions, winners)
    assert row["pool"]["transition"] == "loss"
    assert row["clear_pool"]["winner"] == "third"
    assert row["clear_pool"]["transition"] == "neither"


def test_rescaling_changes_attribution_but_retains_the_pair():
    from scripts.v35.pooled_terms_summary import necessary

    # D=-2, P=3, zero normalization. Pool=+0.5 on its own scale.
    event = dict(direct=-2.0, pool=0.5, changes={"C": 1.0, "shared_correction": 1.5})
    assert necessary(event, 1) == {"C", "shared_correction"}
    assert necessary(event, 2) == {"shared_correction"}
    with pytest.raises(ValueError, match="incomplete"):
        necessary({**event, "pool": 4.0}, 2)
