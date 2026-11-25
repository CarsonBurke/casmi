import polars as pl
import pytest

from scripts.editsearch.c3_inputs import TRAINING_COPIES, _best_allowed, _without_copy_leaks


def test_copy_quarantine_keeps_bag_order_empty_queries_and_other_panel():
    affected = [
        ("clean_z", qid, [13, *rows, 11] if len(rows) > 1 else list(rows))
        for qid, rows in TRAINING_COPIES.items()
    ]
    affected.append(("np500", affected[0][1], affected[0][2]))
    queries = pl.DataFrame(affected, schema=["panel", "qid", "spectra"], orient="row")
    result = _without_copy_leaks(queries)
    assert result["spectra"].to_list() == [[13, 11], [13, 11], [], [], affected[-1][2]]
    with pytest.raises(ValueError, match="no longer binds"):
        _without_copy_leaks(queries.head(1))


def test_catalogue_prefix_refills_after_metric_aliases_and_held_keys():
    rows = pl.DataFrame(
        {
            "qid": [0, 0, 0, 0, 0, 1, 1, 1],
            "score": [20, 19, 18, 17, 16, 2, 1, 0],
            "smiles": ["held", "a", "a alias", "b", "too far", "c", "d", "untouched"],
        }
    )
    keyed = []
    mkeys = {
        "held": "held key", "a": "a key", "a alias": "a key", "b": "b key",
        "c": "c key", "d": "d key",
    }

    def key_batch(batch: pl.DataFrame) -> pl.DataFrame:
        keyed.extend(batch["smiles"].to_list())
        return batch.with_columns(mkey=pl.col("smiles").replace_strict(mkeys))

    result = _best_allowed(rows, key_batch, k=2, held=pl.Series(["held key"]))
    assert sorted(result["smiles"].to_list()) == ["a", "b", "c", "d"]
    assert "untouched" not in keyed
    assert "too far" not in keyed
