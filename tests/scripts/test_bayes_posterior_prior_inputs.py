import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from scripts.bayes_posterior.prior_inputs import _attach, _project_db


def test_catalogue_metadata_requires_an_exact_physical_join():
    candidate = pl.DataFrame({"qid": [17, 17], "ik14": ["one", "two"], "key": ["k1", "k2"],
                              "formula": ["a", "b"]})
    prior = candidate.reverse().with_columns(pc_synonyms=pl.Series([1, None], dtype=pl.Int64))
    identity = tuple(candidate.columns)
    assert _attach(candidate, prior, identity)["pc_synonyms"].to_list() == [None, 1]
    with pytest.raises(ValueError, match="projection incomplete"):
        _attach(candidate, prior.with_columns(key=pl.lit("unrelated")), identity)


def test_catalogue_projection_reads_original_ordinals_across_groups(tmp_path):
    raw = pl.DataFrame({"formula": list("abcdefgh"), "pc_synonyms": [0, 0, 7, 0, None, 2, 3, 5],
                        "in_coconut": [False] * 7 + [True], "in_lotus": [False] * 8})
    path = tmp_path / "db.parquet"
    pq.write_table(raw.to_arrow(), path, row_group_size=3)
    source = pq.ParquetFile(path)
    positions = np.array([0, 2, 4, 7])
    actual = _project_db(source, positions)
    assert actual.drop("db_row").equals(raw[positions])
    assert actual["db_row"].to_list() == list(positions)
    with pytest.raises(ValueError, match="sorted, unique"):
        _project_db(source, np.array([1, 1]))
