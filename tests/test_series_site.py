"""Check rooted bridge orientation, aliases and hypothesis-independent site evidence."""

import numpy as np

from scripts.discovery import series_products as product
from scripts.discovery import series_site as site

c = site.corpus


def chain(h):
    n = len(h)
    labels = np.array([6, 6, 6, 6, 8, 6][:n], np.int64) + 4096 + c.H * np.array(h)
    return labels, np.stack([np.arange(n - 1), np.arange(1, n)], axis=1), np.ones(n - 1, np.int64)


def test_bridge_products():
    z, e, b = chain([3, 2, 2, 2, 0, 3])
    seen = set()
    for a, q, _, _, cut in c.pairs(z, e, b):
        for side, key in enumerate((a, q)):
            assert np.array_equal(product.extract(z, e, b, cut, side), key)
        assert np.array_equal(c.law.code(z, e, b), product.combine(a, q))
        seen.add(cut < 0)
    assert seen == {False, True}


def test_exclude_drawing_not_origin():
    first = chain([3, 2, 2, 2, 1])
    second = chain([3, 2, 2, 2, 0, 3])
    a, b, *_ = next(pair for pair in c.pairs(*first) if pair[-1] == -5)
    assert any(np.array_equal(a, pair[0]) and pair[1][0] == 1 for pair in c.pairs(*second))
    ids = np.array([c.digest(c.law.code(*x)) for x in (first, second)], np.uint64)
    core = np.full(2, c.digest(a), np.uint64)
    groups = np.array([c.digest(b)], np.uint64)
    assert site.count(*first, core, np.array([0, 0]), ids, groups) == (0, 0, 0, 0, 2, 0)
    assert site.count(*first, core, np.array([0, 1]), ids, groups) == (1, 1, 1, 0, 1, 0)
    assert site.count(*second, core, np.array([0, 1]), ids, groups) == (0, 1, 1, 1, 1, 0)


def test_ring_flag_independence():
    z, e, b = chain([2, 2, 2, 2, 0])
    e = np.vstack([e, [4, 0]])
    b = np.r_[b, 1]
    assert all(cut < 0 for *_, cut in c.pairs(z, e, b))
    for a, q, _, _, _cut in c.pairs(z + c.law.RING, e, b):
        assert np.array_equal(c.law.code(z, e, b), product.combine(a, q))
