import numpy as np
import polars as pl
import pytest

from scripts.editproposer.evaluate import (
    Menus,
    batch_rows,
    chunks,
    issue,
    score_issuance,
    tie_hit,
    validate_menu,
)


def test_chunk_plan_pads_only_to_existing_menu_rows():
    offsets = np.array([0, 3, 4, 12])
    actions = np.zeros((12, 5), dtype=np.int16)
    validate_menu(actions, offsets, 3)
    parent, start, length = chunks(offsets, 4)
    np.testing.assert_array_equal(parent, [0, 1, 2, 2])
    np.testing.assert_array_equal(start, [0, 3, 4, 8])
    np.testing.assert_array_equal(length, [3, 1, 4, 4])
    batch, live = list(batch_rows(len(parent), 3))[-1]
    np.testing.assert_array_equal(batch, [3, 3, 3])
    assert live == 1
    with pytest.raises(ValueError, match="offsets"):
        validate_menu(actions, np.array([0, 2, 1, 12], dtype=np.uint64), 3)


def test_parent_prefix_keeps_searching_after_invalid_products_and_key_duplicates():
    parents = pl.DataFrame({"mkey": ["self_a", "self_b"]})
    offsets = np.array([0, 6, 9])
    logits = np.array([.8, .7, .5, .3, .9, .1, .6, .4, .2])
    drawings = ["alias", "another", "ignored", "last", None, "surplus", "own", "fresh", "third"]
    keys = {"alias": "A", "another": "A", "ignored": "", "last": "B", "surplus": "C",
            "own": "self_b", "fresh": "D", "third": "E"}
    drawn = []

    def drawing(case, row):
        assert offsets[case] <= row < offsets[case + 1]
        drawn.append(row)
        return drawings[row]

    menus = Menus(parents, offsets, logits, drawing, lambda d: [keys[x] for x in d])
    final = menus.resolve({(0, 1), (1, 1)})
    assert [final[i, 1][1] for i in range(2)] == ["B", "E"]
    first = menus.resolve({(0, 0), (1, 0)})
    assert [first[i, 0][1] for i in range(2)] == ["A", "D"]
    assert 5 not in drawn


def test_round_robin_uses_each_key_once_and_preserves_omitted_queries():
    parents = pl.DataFrame({"panel": ["z"] * 3, "qid": [7] * 3, "case": [1, 2, 0],
                            "rank": [1, 2, 1], "source": ["writer", "db", "db"],
                            "mkey": ["stored_writer", "stored_db2", "stored_db1"]})
    options = [[(0, "A", "a", 10.), (1, "B", "b", 9.)], [(2, "A", "a2", 20.), (3, "C", "c", 19.)],
               [(4, "D", "d", 12.)]]
    def resolve(requests):
        return {(case, depth): options[case][depth] if depth < len(options[case]) else None
                for case, depth in requests}

    result = issue(parents, resolve, per_parent=2, limit=4)
    full = result["all"]
    assert full["mkey"].to_list() == ["A", "D", "B", "C"]
    assert result["catalogue_analog"]["mkey"].to_list() == ["A", "D", "B"]
    truth = pl.DataFrame({"panel": ["z"] * 3, "qid": [6, 7, 8], "mkey": ["B"] * 3,
                          "perm_exact_formula": [False] * 3, "perm_from": [6, 8, 7]})
    checked = score_issuance(full, truth)
    assert checked["rank"].to_list() == [None, 3, None]
    np.testing.assert_allclose(checked["rr"], [0., 1 / 3, 0.])


def test_conditional_action_hit_marginalizes_tied_positives():
    scores = np.array([1., 1., 1., 0.])
    positive = np.array([True, True, False, False])
    assert tie_hit(scores, positive, 1) == pytest.approx(2 / 3)
    assert tie_hit(scores, positive, 2) == 1.
