import polars as pl
import pytest

from scripts.iso_rag.stage_clean_z import dispositions, nominate, rank_keyed


def test_native_projection_keeps_the_full_query_denominator():
    q = pl.DataFrame({"qid": [3, 7, 11, 13, 23], "spectra": [[10, 11], [11], [22], [], [12]]})
    native = pl.DataFrame({"qid": [3, 7, 13, 23], "spectra": [[10, 11], [10, 11], [3], [12]],
                           "native": ["z-np"] * 4})
    assert dispositions(q, native).select("qid", "status").rows() == [
        (3, "native_compatible"), (7, "changed_acquisitions"), (11, "missing_native_bucket"),
        (13, "scanless"), (23, "native_compatible"),
    ]
    with pytest.raises(ValueError, match="ambiguous"):
        dispositions(q, pl.concat([native, native.head(1)]))


def test_catalogue_nomination_cannot_pick_inserted_truths_and_deduplicates_keys():
    q = pl.DataFrame({"qid": [1], "formula": ["C2H6"]})
    native = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1, 2, 1],
        "ik14": ["truth", "b", "a", "c", "d", "other", "missing"],
        "isomer_row": [-1, 2, 3, 4, 5, 6, 7],
        "row": [8, 7, 9, 10, 11, 12, 13], "ok": [True, True, True, True, False, True, True],
    })
    scores = pl.DataFrame({
        "qid": [1, 1, 1, 1, 1, 2, 1],
        "ik14": ["truth", "b", "a", "c", "d", "other", "missing"],
        "score": [99., 2., 2., 1., 95., 96., None],
    })
    picks = nominate(native, scores, q, width=3)
    assert picks["ik14"].to_list() == ["a", "b", "c"]
    keyed = picks.with_columns(
        key=pl.Series(["A" * 14, "A" * 14, "B" * 14]),
        smiles=pl.Series(["CC", "CC", "OO"]),
    )
    assert rank_keyed(keyed).select("ik14", "rank").rows() == [("a", 0), ("c", 1)]
    with pytest.raises(ValueError, match="omits"):
        nominate(native, scores.filter(pl.col("ik14") != "c"), q, width=3)
