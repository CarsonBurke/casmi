import polars as pl
import pytest

from casmi.omni.c3_live import checked_nominees, checked_scores, physical_queries


@pytest.fixture
def rows():
    # The query order differs from the source, and qid 7 spans two formula hypotheses.
    return pl.DataFrame({
        "qid": [7, 7, 2], "key": ["A" * 14, "B" * 14, "A" * 14],
        "rank": [1, 2, 1], "smiles": ["CC", "CCC", "CC"], "formula": ["C2H6", "C3H8", "C2H6"],
    })


def test_complete_prefix_with_physical_scans_and_exact_score_order(rows):
    got = checked_nominees(rows)
    q = pl.DataFrame({"qid": [2, 7], "spectra": [[10], [59, 60]]})
    assert physical_queries(got, q, 61).rows() == [(7, [59, 60]), (2, [10])]
    scores = got.select("qid", ik14="key").with_columns(score=pl.Series([0.5, 0.4, 0.3]))
    assert checked_scores(got, scores).rows() == [(7, "A" * 14, 1, 0.5), (7, "B" * 14, 2, 0.4), (2, "A" * 14, 1, 0.3)]


def test_rejects_duplicate_key_and_noncontiguous_prefix(rows):
    with pytest.raises(ValueError, match="duplicate"):
        checked_nominees(rows.with_columns(pl.lit("A" * 14).alias("key")))
    with pytest.raises(ValueError, match="contiguous"):
        checked_nominees(rows.with_columns(rank=pl.Series([1, 3, 1])))


@pytest.mark.parametrize("scans", [[60, 60], [62], [None], []])
def test_rejects_bad_scan_ordinal(rows, scans):
    q = pl.DataFrame({"qid": [2, 7], "spectra": [[10], scans]}, schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    with pytest.raises(ValueError, match="acquisitions"):
        physical_queries(rows, q, 61)


def test_rejects_fractional_acquisition_ids(rows):
    q = pl.DataFrame({"qid": [2, 7], "spectra": [[10.0], [59.5, 60.0]]})
    with pytest.raises(ValueError, match="integer"):
        physical_queries(rows, q, 61)


def test_rejects_missing_and_reordered_scored_rows(rows):
    scores = rows.select("qid", ik14="key").with_columns(score=pl.Series([0.5, 0.4, 0.3]))
    for bad in (scores.reverse(), scores.head(2), scores.with_columns(score=pl.Series([0.5, None, 0.3]))):
        with pytest.raises(ValueError, match="signed input order"):
            checked_scores(rows, bad)
