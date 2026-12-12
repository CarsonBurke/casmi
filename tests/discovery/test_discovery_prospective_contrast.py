import numpy as np
import pytest

from scripts.discovery import prospective_contrast as c
from scripts.discovery import prospective_contrast_audit as audit


def test_expected_contrast_counts_unordered_same_formula_pairs_and_both_event_families():
    p = np.array([0.4, 0.3, 0.1, 0.2])
    g = np.array([1, 1, 1, 2], np.uint32)
    h = np.zeros((4, 1), np.uint8)
    a = np.array([[2, 0, 3], [2, 1, 3], [3, 1, 2], [2, 1, 2]], np.uint8)
    menu = c.Slate(g, h, p)
    result = menu.choose(np.array([8, 10, 7]), a, 5)
    assert np.allclose(result.left, [0.07, 0.16, 0.07])
    assert result.order.tolist() == [1, 2, 0]
    assert result.refinements == 2
    assert result.right is None


def test_shadow_choice_invariant_to_all_side_swaps_and_occurrence_orders():
    menu = c.Slate(np.ones(3, int), np.zeros((3, 0), np.uint8), np.array([0.5, 0.2, 0.3]))
    a = np.array([[3, 2, 0], [3, 2, 2], [3, 0, 0]], np.uint8)
    b = np.array([[1, 1, 0], [2, 1, 0], [3, 1, 0]], np.uint8)
    x = np.array([100, 10, 5])
    chosen = audit.alternative(menu, x, a, b)
    assert chosen.order[0] == 0 and chosen.refinements == 1
    for bits in range(8):
        mask = (bits >> np.arange(3)) & 1
        left, right = np.where(mask, b, a), np.where(mask, a, b)
        view = menu.choose(x[::-1], left[:, ::-1], 3, shadow=right[:, ::-1])
        assert np.array_equal(x[chosen.order], x[::-1][view.order])


def test_all_real_partitions_preserved_with_less_than_k_occurrences_even_zero_mass():
    k = 8
    g = np.ones(k, int)
    h = np.zeros((k, 0), np.uint8)
    w = c.probability(np.array([1e4] + [-1e4] * (k - 1)))
    assert w[0] == 1
    one = c.Slate(g, h, w)
    extra = np.eye(k, dtype=np.uint8)
    choice = one.choose(np.arange(k), extra, k - 1)
    assert choice.refinements == k - 1
    assert len(np.unique(c.classes(g, extra[:, choice.order]))) == k
    empty = one.choose(np.arange(0), h, 96, shadow=h)
    assert empty.order.size == empty.refinements == 0
    assert one.choose(np.arange(k), extra, 0).order.size == 0


def test_weighted_gram_trace_equal_to_direct_pair_distances_with_orthogonal_addition():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    g = np.array([2, 2, 5, 5])
    h = np.array([[0], [3], [1], [1]], np.uint8)
    x = np.array([[2], [2], [2], [3]], np.uint8)
    a, b = audit.raw_gram(g, h), audit.raw_gram(g, x)
    assert np.allclose(audit.geometry(g, p, (a, b)), [1, 2, 1, 1.6, 0.04, 0.12, 0.12])
    assert np.isclose(audit.geometry(g, p, (a, a))[-1], 0)
    assert not audit.geometry(g, p, (a * 0, b * 0)).any()


def test_bad_controls_fail_closed_and_packing_preserves_both_bits():
    bits = np.zeros((2, 4, 2, 12), np.uint8)
    bits[1, 3, :, -1] = 128
    assert audit.marks(bits)[3, -1] == 3
    g = np.array([1, 1])
    z = np.zeros((2, 2), np.uint8)
    menu = c.Slate(g, z, np.full(2, 0.5))
    with pytest.raises(ValueError, match="distinct"):
        menu.choose(np.array([1, 1]), z, 2)
    with pytest.raises(ValueError, match="misaligned"):
        menu.choose(np.arange(2), z, 2, shadow=z[:, :1])
    with pytest.raises(ValueError, match="presence"):
        menu.choose(np.arange(2), z + 4, 2)
    with pytest.raises(ValueError, match="weights"):
        c.Slate(g, z, np.array([0, np.nan]))
