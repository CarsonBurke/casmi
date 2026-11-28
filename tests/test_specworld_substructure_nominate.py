import numpy as np
import polars as pl
import pytest

from scripts.specworld.substructure_nominate import drawing_winners, exclusions, first_formula, nominate_batch


def test_first_formula_uses_first_readable_rank_and_preserves_empty_queries():
    roles = pl.DataFrame({
        "panel": ["w1", "w1", "h1-k128"], "qid": [4, 5, 4], "bag_id": [10, 11, 12],
        "truth_formula": ["C2H6", "C3H8", "C4H10"],
    })
    candidates = pl.DataFrame({
        "panel": ["w1", "w1", "w1", "h1-k128"], "qid": [4, 4, 4, 4], "bag_id": [10, 10, 10, 12],
        "rank": [3, 0, 2, 1], "ok": [True, False, True, True],
        "formula": ["C2H6", "C2H6", "CH4", "C5H12"],
        "is_true": [True, False, False, False],
    })
    assert first_formula(roles, candidates)["formula"].to_list() == ["CH4", None, "C5H12"]
    with pytest.raises(ValueError, match="unambiguous"):
        first_formula(roles, pl.concat((candidates, candidates)))


def test_nomination_masks_both_c3_drawings_and_refills_distinct_top_k():
    scores = np.array([8.0, 9.0, 10.0, 8.0, 4.0, 10.0, -np.inf])
    identities = np.array([0, 1, 2, 3, 4, 2, 5])
    live = drawing_winners(scores, identities, reps=6)
    assert live.tolist() == [0, 1, 2, 3, 4]
    catalogue = np.array([b"A", b"B", b"C", b"B", b"D", b"C", b""], dtype="S14")
    lookups = []

    def read(rows):
        lookups.extend(rows)
        return catalogue[rows]

    requests = [(live, scores[live], {b"C"}), (live, scores[live], {b"B"})]
    first, second = nominate_batch(requests, read, 3)
    assert first[0].tolist() == [1, 0, 4]
    assert first[1] == ["B", "A", "D"]
    assert second[0].tolist() == [2, 0, 4]
    assert second[1] == ["C", "A", "D"]
    assert len(lookups) == len(set(lookups)) == 5


def test_exclusions_are_bound_to_physical_query_and_role():
    roles = pl.DataFrame({"panel": ["w1", "h1-k128"], "qid": [4, 4], "bag_id": [10, 12]})
    mask = roles.head(1).with_columns(metric_key=pl.lit("ABCDEFGHIJKLMN"))
    assert exclusions(mask, roles) == {("w1", 4, 10): {b"ABCDEFGHIJKLMN"}}
    with pytest.raises(ValueError, match="unknown query"):
        exclusions(mask.with_columns(bag_id=pl.lit(12)), roles)
