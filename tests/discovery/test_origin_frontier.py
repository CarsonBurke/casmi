import numpy as np

from scripts.discovery.origin_frontier import c, curve, frontier


def test_stable_ties_and_unpaid():
    rng = np.random.default_rng(18)
    z = -np.sort(rng.integers(-3, 4, (50, 7)), axis=1).astype(float)
    take = np.arange(7)[None] < rng.integers(2, 8, (len(z), 1))
    member = rng.random(z.shape) < 0.4
    y = rng.integers(1, 10, len(z))
    y = np.where(y <= take.sum(1), y, 0)
    w = np.arange(len(z), dtype=float) / len(z)
    a, rows, delta, t, after, ends = path = curve(z, take, member, y)
    moves = np.r_[0, np.cumsum(w[rows] * delta)[ends]]
    ref = []
    for price in np.arange(-8, 8, 0.5):
        change = ((t < price) | ((t == price) & ~after)).sum()
        v = c.credit(c.rerank(z + price * member, take, y))
        ref.append(w @ v)
        np.testing.assert_allclose(w @ a + moves[change], w @ v)
    np.testing.assert_allclose(frontier(path, w)["best"], max(ref))
    assert not curve(z, take, member, np.zeros(50, int))[1].size
