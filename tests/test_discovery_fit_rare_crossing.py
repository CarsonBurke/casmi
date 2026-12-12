import numpy as np
import pytest

from scripts.discovery import fit_rare_crossing as crossing


def test_crossing_keys_are_physical_owner_and_slot():
    old = np.array([[4, 9, -1, -1], [0, 4, 1, -1]])
    new = np.array([[9, 1, 0, -1], [4, 0, 9, 1]])
    a, b = crossing.align(old, new)
    assert a.tolist() == [[-1, 0, -1, -1], [1, 0, 3, -1]]
    assert b.tolist() == [[1, -1, -1, -1], [1, 0, -1, 2]]
    new[0, 1] = 9
    with pytest.raises(ValueError, match="duplicate"):
        crossing.align(old, new)


def _toy(weights, flags):
    weights, flags = np.array(weights, float), np.array(flags)
    totals = np.r_[weights.sum(), weights @ crossing.rare.BITS[flags]]
    with np.errstate(divide="ignore"):
        return np.log(weights), flags, np.log(totals).astype(np.float32)


def test_post_shift_tail_bounds_contain_direct_full_inventory_rank():
    prices, flags, totals = _toy([41, 36, 34, 26, 22, 15, 9, 6, 4, 3], [4, 3, 0, 7, 1, 31, 17, 3, 20, 0])
    for shift in (
        [0, 0, 0, 0, 10, 0],
        [1.8, -0.3, -0.1, 0.15, -2.4, 1],
        [-3, 2, 1.1, 0.7, 0.8, -1.4],
    ):
        effects = crossing.rare.BITS @ shift
        full = prices + effects[flags]
        for k in (2, 5, 8):
            for i in range(len(prices)):
                result = crossing.bounds(
                    prices[:k], flags[:k], totals, prices[i], flags[i], effects, min(i, k)
                )
                actual = 1 + int((full > full[i]).sum())
                lo, hi = result["rank_capped_k_plus_one"]
                assert lo <= min(actual, k + 1) <= hi
                if result["status"] == "inside":
                    assert actual <= k
                if result["status"] == "outside":
                    assert actual > k


def test_omitted_answer_cannot_exceed_the_signed_cut_or_marginal():
    prices, flags, totals = _toy([20, 12, 9, 5], [0, 0, 0, 16])
    change = crossing.rare.BITS[:, 4] * 4
    with pytest.raises(ValueError, match="cutoff"):
        crossing.bounds(prices[:3], flags[:3], totals, np.log(10), 16, change, 3)
    with pytest.raises(ValueError, match="source mass"):
        crossing.bounds(prices[:3], flags[:3], totals, np.log(7), 16, change, 3)
    assert crossing.bounds(prices[:3], flags[:3], totals, prices[3], 16, change, 3)["status"] == "inside"
