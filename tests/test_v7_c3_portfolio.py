import numpy as np
import polars as pl
import pytest

from scripts.v7_c3_portfolio.portfolio import PlacementShelf

A, B, C, D, E, F, G = (k * 14 for k in "ABCDEFG")


def fixture():
    bags = pl.DataFrame({"qid": [11, 22], "bag_id": [1, 2], "truth_key": [A, C]})
    rows = pl.DataFrame({
        "qid": [11, 11, 11, 11, 22], "bag_id": [1, 1, 1, 1, 2],
        "ik14": [A, F, B, G, G], "key": [A, A, B, G, G],
        "is_true": [True, True, False, False, False], "score": [5., 1., 5., 2., np.nan],
    })
    return bags, rows


def test_issue_interleaves_literal_tie_blocks_on_unique_parent_keys():
    bags, rows = fixture()
    shelf = PlacementShelf(rows, bags, "score")
    np.testing.assert_allclose(shelf.raw_rr, [.75, 0.])
    plan = pl.DataFrame({"qid": [11, 22], "keys": [[D, E, C], [C]], "slots": [[1, 1, 3], [5]]})
    rr, stats = shelf.replay(plan)
    np.testing.assert_allclose(rr, [(1 / 3 + 1 / 4) / 2, 1.])
    assert stats == {"acted": 2, "issued_keys": 4, "issued_truths": 1, "literal_tie_changes": 0}


def test_generated_key_cannot_duplicate_any_parent_drawing_even_unscored():
    bags, rows = fixture()
    shelf = PlacementShelf(rows, bags, "score")
    plan = pl.DataFrame({"qid": [11, 22], "keys": [[], [G]], "slots": [[], [1]]})
    with pytest.raises(ValueError, match="existing parent"):
        shelf.replay(plan)


def test_no_action_retains_exact_parent_rr():
    bags, rows = fixture()
    shelf = PlacementShelf(rows, bags, "score")
    plan = pl.DataFrame({"qid": [11, 22], "keys": [[], []], "slots": [[], []]})
    rr, stats = shelf.replay(plan)
    np.testing.assert_array_equal(rr, shelf.raw_rr)
    assert not stats["acted"]
