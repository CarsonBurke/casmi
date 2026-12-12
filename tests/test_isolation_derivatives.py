import numpy as np
import polars as pl

from scripts.discovery.isolation_derivatives import DELTAS, score, shared


def test_edges_and_opening_epoch():
    a = pl.DataFrame(dict(idx=[0, 0, 1, 2], core=["x", "x", "x", "y"]))
    assert sorted(shared(a, ["core"]).rows()) == [(0, 1), (1, 0)]
    t = pl.DataFrame(dict(key=["A", "B", "C"], first=[2010, 2014, 2014], mono=[100.0, 100.0, 110.0]))
    e = pl.DataFrame(dict(idx=[0, 1], first=[2014, 2010], mono=[100.0, 100.0]))
    z = score(t, e)
    np.testing.assert_allclose(np.exp(z["series"]), [2, 2, 1])
    np.testing.assert_allclose(np.exp(z["edit"][:, DELTAS == 0]).ravel(), [2, 1.5, 1])
    np.testing.assert_allclose(np.exp(z["rate"]), [2 / (4 + np.exp2(-np.arange(5) / 4).sum())] * 2 + [0.2])
