import polars as pl
import pytest

from scripts.editsearch.c3_w1_writer_issue import issue_scores, nominate
from scripts.iso_unified.evaluate import expected_rr


def test_nomination_is_prompt_local_and_excludes_the_full_parent_shelf():
    incumbent, a, b, c, d = [str(i).zfill(14) for i in range(5)]
    draws = pl.DataFrame({
        "qid": [1] * 7,
        "formula_order": [1, 1, 1, 1, 2, 2, 2],
        "draw_idx": [0, 1, 2, 3, 0, 1, 2],
        "key": [incumbent, a, a, b, a, c, d],
        "q": [1., 0., -1., -2., 11., 10., 9.],
        "joint_score": [1., 0., -1., -2., 1., 10., 9.],
    })
    shelf = pl.DataFrame({"qid": [1], "key": [incumbent]})
    assert nominate(draws, shelf)["key"].to_list() == [a]
    assert nominate(draws, shelf, score="joint_score")["key"].to_list() == [c]


def test_insertion_preserves_expected_ties_and_collapses_incumbent_tautomers():
    bags = pl.DataFrame({"bag_id": [1, 2, 3]})
    incumbent = pl.DataFrame({
        "qid": [1] * 7 + [2],
        "bag_id": [1] * 7 + [2],
        "ik14": ["a1", "a2", "b", "c", "d", "e", "t", "x"],
        "key": ["a", "a", "b", "c", "d", "e", "t", "x"],
        "legacy_2q": [10., 9., 8., 7., 6., 6., 5., float("nan")],
        "is_true": [False] * 6 + [True, False],
    })
    picked = pl.DataFrame({
        "qid": [1, 2, 3],
        "bag_id": [1, 2, 3],
        "key": ["false", "true2", "true3"],
        "is_true": [False, True, True],
    })
    issued = issue_scores(incumbent, picked)
    measured = expected_rr(bags, issued, ("slot_1", "slot_5", "slot_25"))
    assert measured["slot_1"].to_list() == pytest.approx([1 / 7, 1, 1])
    assert measured["slot_5"].to_list() == pytest.approx([1 / 7, 1, 1])
    assert measured["slot_25"].to_list() == pytest.approx([1 / 6, 1, 1])
