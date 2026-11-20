import polars as pl
import pytest

from scripts.hardneg import catalogue


def test_issuer_ignores_labels_keeps_all_eligible_and_signed_non_nominations():
    a, b, c, d = (x * 14 for x in "ABCD")
    q = pl.DataFrame({"bag_id": ["a", "b", "c"], "formula": ["CH4", "CH4", "O2"], "truth_key": [a, b, d]})
    db = pl.DataFrame(
        {
            "formula": ["CH4"] * 5,
            "metric_key": [a, b, b, c, d],
            "np": [False, False, True, True, True],
            "smiles": ["A", "B1", "B2", "C", "D"],
            "frozen_row": [0, 1, 2, 3, 4],
        }
    )
    excluded = pl.DataFrame({"metric_key": [d]})
    eligible, issued = catalogue.issue(q, db, excluded, limit=2)
    assert eligible.filter(pl.col("metric_key") == b).select("smiles", "np").rows() == [("B2", True)]
    assert set(eligible["metric_key"]) == {a, b, c}
    assert set(issued["metric_key"]) == {b, c}
    assert issued["bag_id"].n_unique() == 2
    # Flip labels, reorder physical inputs. Both complete rosters and actual nominations must be identical.
    alt = q.with_columns(truth_key=pl.col("truth_key").reverse())
    changed = catalogue.issue(alt, db.reverse(), excluded, limit=2)
    assert all(left.equals(right) for left, right in zip((eligible, issued), changed, strict=True))
    query_rows = pl.DataFrame({"bag_id": ["a", "a", "b", "c"], "metric_key": [a, b, b, d]})
    probe = catalogue.project(query_rows, q, issued)
    assert probe["catalogue_nominated"].to_list() == [False, True, True, False]
    with pytest.raises(ValueError, match="unregistered"):
        catalogue.project(query_rows.with_columns(bag_id=pl.lit("outside")), q, issued)
