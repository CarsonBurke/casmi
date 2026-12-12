import numpy as np

from scripts.discovery.retrieval_blockage import attribution, blockers


def test_four_categories_missing_and_twenty_five_cutoff():
    live = np.array([True, False, True, True])
    counts = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 24, 0, 0], [0, 25, 0, 0]])
    rr, credit = attribution(live, counts)
    assert np.allclose(credit[0], 0.2)
    assert np.allclose(rr["raw"], [0.2, 0, 0.04, 0])
    assert np.allclose(rr["intersection"], [0.5, 0, 1, 1])
    assert np.allclose(credit[3], [0, 1, 0, 0])


def test_alias_and_asymmetric_source_and_formula():
    rows, credit = blockers(
        np.arange(6),
        np.array([0, 0, 0, 0, 0, 1]),
        np.array(list("ABABCX")),
        np.array(list("CZ")),
        np.array([1, 2, 1, 3, 1, 3]),
        np.array([0, 1, 1, 0, 1, 0], bool),
    )
    assert np.allclose(rows["raw"], [1 / 3, 0])
    assert np.allclose(rows["formula"], [1 / 2, 0])
    assert np.allclose(rows["source"], [1 / 2, 0])
    assert np.allclose(rows["intersection"], [1, 0])
    assert np.allclose(credit[0], [0, 1 / 3, 1 / 3, 0])
