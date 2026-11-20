import numpy as np
import pytest

from casmi.bench.catalogue import clustered_delta, query_rr


def test_formula_read_collapses_aliases_and_keeps_unscored_truth():
    identities = np.array([50, 51, 50, 53])
    assert query_rr(np.array([.1, .8, .8, .2]), identities, 50) == (.75, True)
    assert query_rr(np.array([np.nan, .8, np.nan, .2]), identities, 50) == (0.0, False)
    with pytest.raises(ValueError, match="one finite score or NaN"):
        query_rr(np.array([.1, .2]), identities, 50)


def test_cluster_bootstrap_uses_mass_from_whole_clusters():
    values = np.array([[0.0, 2.0], [1.0, 2.0], [.5, 2.0]])
    report = clustered_delta(values, np.array([1.0, 1.0, 2.0]), np.array([7, 7, 9]), 64)
    assert report == {"clusters": 2, "cluster_ess": 2.0, "delta": [.5, 2.0], "ci95": [[.5, .5], [2.0, 2.0]]}
