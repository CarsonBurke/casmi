"""The v13 denominator is the sum of the top 25 probabilities within a source."""

import numpy as np

from scripts.discovery.v13_source_impact import order, rank, split


def test_mass_and_source_are_complementary():
    ix = np.arange(120)
    owner = ix // 60
    hyp = ix % 60 >= 30
    group = 2 * owner + hyp
    old = -ix * 0.01
    native = (ix % 3) * 1.0 + group * 3
    _, a = next(split(old, native, owner, hyp, ix, [0.25]))
    np.testing.assert_allclose(a["within"] + a["source"], a["raw"] + old, atol=1e-14)
    np.testing.assert_allclose(rank(group, ix, a["within"])[1], rank(group, ix, old)[1], atol=1e-14)
    for value in np.unique(group):
        sel = group == value
        np.testing.assert_array_equal(np.sort(a["both"][sel]), np.sort(old[sel]))
    assert np.array_equal(a["member"][hyp], old[hyp]) and np.array_equal(a["hypothesis"][~hyp], old[~hyp])


def test_literal_alias_collapse_and_empty_keys():
    idx = order(
        np.array([1, 0, 0, 0, 1]),
        np.arange(5),
        np.array([1.0, 2.0, 3.0, 4.0, 1.0]),
        np.array([1, 2, 2, 4, 3]),
        np.array([True, True, True, False, True]),
    )
    assert idx.tolist() == [2, 0, 4]
