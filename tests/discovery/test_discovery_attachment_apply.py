from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import attachment_apply_issue as apply
from scripts.discovery.attachment_apply_fit import roles


def test_projection_masks_are_intersection_with_both_training_roles():
    fold = np.array([0, 1, 2, 3, 2])
    train = np.array([1, 1, 0, 1, 1], bool)
    keep = np.array([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], bool)
    assert roles(fold, train, keep).tolist() == [
        [False, False, False, True, False],
        [False, True, False, False, True],
    ]


def test_site_odds_act_only_as_a_normalized_likelihood_ratio():
    p = np.array([0.8, 0.1, 0.1])
    q = np.array([0.4, 0.3, 0.3])
    z = apply.shift(SimpleNamespace(logits=np.log(q) + 10.0, structural=np.log(p) - 3.0))
    np.testing.assert_allclose(np.exp(z) * p, q)
    assert apply.confident(np.log(np.array([0.81, 0.19])))
    assert not apply.confident(np.log(np.array([0.79, 0.21])))


def test_live_requires_projected_root_and_a_legal_route():
    keys = (b"a", b"b", b"c", b"d")
    index = {b"a": 1, b"b": 2, b"c": 3}
    sizes = np.array([2, 6, 6, 6])
    candidates = apply.live(keys, index, 0, sizes, np.array([1, 3]))
    assert candidates == [(0, (0, 1), 0), (2, (0, 3), 1)]
    assert apply.live(keys, index, 0, sizes, np.array([], int)) == []


def test_interleaved_groups_protect_other_incumbents_and_prior_slots():
    original = [0, 1, 2, 3, 4]
    plans = [([0, 2], [4, 9, 8, 2, 0]), ([3], [9, 1, 6, 3])]
    result = apply.protected_swap(original, plans, lambda i: 9 if i == 8 else i)
    assert result == [9, 1, 2, 6, 4]
    assert apply.protected_swap(original, [], str) == original
    with pytest.raises(ValueError, match="overlapping"):
        apply.protected_swap(original, plans + [([2], [2])], str)


def test_zero_and_singleton_leaders_pass_unchanged():
    class MockModel:
        def observations(self, scans):
            return None

    space = SimpleNamespace(pairs=np.empty(0, np.int64))
    assert apply.contest(MockModel(), None, space, np.empty(0), [], {}, [])[:3] == ([], [], [])


def test_invert_signed_products_ignores_internal_branches_and_negative_charges():
    from scripts.discovery.attachment_apply_unlock import split_product

    assert split_product("[NH+](-[CH3])(-[O-])-[CH3]") == ("[NH+](-[CH3])(-[O-])", "[CH3]")
    with pytest.raises(ValueError, match="signed bridge"):
        split_product("[NH+](-[C])(-[O-])")
