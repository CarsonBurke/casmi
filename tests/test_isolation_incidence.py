import numpy as np
import polars as pl
from scipy.optimize import check_grad

from scripts.discovery.isolation_incidence import partition
from scripts.discovery.isolation_incidence_grade import objective


def test_event_choice_gradient():
    x = np.arange(15).reshape(5, 3) / 7
    args = (
        x,
        np.arange(5.0),
        np.array([1.0, 1.0, 0.0, 0.0, 1.0]),
        np.array([0, 3]),
        np.array([0, 0, 0, 1, 1]),
    )
    assert (
        check_grad(
            lambda b: objective(b, *args)[0], lambda b: objective(b, *args)[1], np.array([0.2, 0.11, -0.1])
        )
        < 1e-5
    )


def test_purge_any_article_or_scaffold():
    test = pl.DataFrame(dict(key=["A"], fold=[0], metric=["A"], formula=["OH"], scaffold=["B"]))
    train = pl.DataFrame(
        dict(key=list("CDEF"), metric=list("CDEF"), formula=["H2"] * 4, scaffold=list("BEDF"))
    )
    events = pl.DataFrame(
        dict(
            key=list("ACDEF"),
            doi=list("abacd"),
            year=[2000, 2000, 2001, 2002, 2003],
            formula=["OH"] + ["H2"] * 4,
        )
    )
    allowed, _ = partition(events, train, test, 0)
    assert sorted(allowed["key"].to_list()) == ["E", "F"]


def test_width_precedes_candidate_filter():
    from scripts.discovery.isolation_incidence_width import WIDTH, corrected, update

    event = pl.DataFrame(dict(key=["a", "b", "c"], doi=["r", "r", "r"], formula=["O", "O", "N"]))
    z = pl.DataFrame({"key": ["a"], **{k: [0.0] for k in WIDTH}})
    x = update(z, corrected(event))
    np.testing.assert_allclose([x["breadth"][0], x["peers"][0]], np.log([3, 2]))
