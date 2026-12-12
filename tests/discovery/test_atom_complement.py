from types import SimpleNamespace

import numpy as np

from scripts.discovery import atom_complement as c


def sample():
    rng = np.random.default_rng(37)
    a = -np.arange(15)[None, :] * np.ones((15, 1)) / 15
    x = rng.integers(-4, 4, size=(15, 15)).astype(float)
    y = np.arange(-1, 14)
    valid = np.ones_like(a, bool)
    valid[:, 14] = False
    valid[0] = False
    return SimpleNamespace(
        anchor=a,
        valid=valid,
        y=y,
        live=y >= 0,
        before=1 / np.maximum(y + 1, 1),
        scores=dict(x=x),
        weight=np.ones(15) / 15,
        member=(x > 0),
    )


def test_events():
    p = sample()
    x = p.scores["x"]
    base, t, w = c.line(p, x)
    for a in np.linspace(-0.9947, 0.9997, 50):
        moved, _ = c.grade(p, p.anchor + a * x)
        np.testing.assert_allclose(base + w[t < a].sum(), p.weight @ (moved - p.before), atol=1e-10)
    result = c.frontier([p, p], "x")
    assert result["worst"] == result["maxima"][0]


def test_group():
    p = sample()
    z = p.scores["x"]
    moved, _ = c.grade(p, z, True)
    order = dict(c.data.route.permutations(z, p.member, p.valid))["fixed"]
    expected = (order[p.live] == p.y[p.live, None]).argmax(1)
    np.testing.assert_array_equal(moved[p.live], 1 / (1 + expected))


def test_fisher_fit():
    p = sample()
    x = p.scores["x"][p.live]
    y = x.argmax(1)
    a = c.fit_offset(x[..., None], p.anchor[p.live], y, np.ones(len(x)))
    assert 0 < a[0] < 5
