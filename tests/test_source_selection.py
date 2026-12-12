from types import SimpleNamespace

import duckdb
import numpy as np
import polars as pl
from scipy.optimize import check_grad
from scipy.sparse import csr_matrix

from scripts.discovery import source_selection_data as data
from scripts.discovery import source_selection_fit as fit
from scripts.discovery import source_selection_issue as issue
from scripts.discovery.retrieval_free_grade import source_positions


def test_checksum_and_word_aggregation():
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("CREATE TABLE chosen AS SELECT 1 AS cid, 3 AS idx")
        con.execute("CREATE TABLE example(cid INT,syn VARCHAR)")
        con.execute(
            "INSERT INTO example VALUES (1,'50-00-0'),(1,'50-00-1'),(1,'14992-62-2'),(1,'gamma'),(2,'other')"
        )
        f = data.synonyms(con, "example")
        assert f.select("idx", "cas_count", "oldest", "ordinary").row(0) == (3, 2, 50, 1)


def test_gradient_with_missing_target_group():
    x = csr_matrix(np.arange(10).reshape(5, 2) / 8)
    args = (x, np.arange(5.0), np.array([2, 3]), np.array([0, 2]), np.array([1, 3]))
    err = check_grad(
        lambda v: fit.objective(v, *args)[0], lambda v: fit.objective(v, *args)[1], np.array([0.2, 0.1])
    )
    assert err < 1e-5


def test_limited_positions_and_conflicting_rosters():
    keys = np.array([b"a", b"b", b"c", b"d"])
    z = np.array([1.0, 2.0, 3.0, 4.0])
    model = SimpleNamespace(keys=keys, valid=np.array([1, 1, 0, 1], bool), registration=z, expanded=z, cas=z)
    v = issue.pricing(model, z, keys, np.array([1, 0, 1, 1], bool))
    assert v["registration"].tolist() == [0.5, 0.0, 0.0, 2.0]
    slots = pl.DataFrame(dict(qid=[1] * 4, formula=["C"] * 4, ik14=["a", "b", "c", "d"]))
    op = source_positions(slots, -z, v["active"])
    assert op.adjust(v["registration"], 4).tolist() == [-3.0, -1.0, -2.0, 0.0]
