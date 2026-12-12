from types import SimpleNamespace

import numpy as np

from scripts.discovery import atom_complement_simplex as s


def test_cells():
    rng = np.random.default_rng(82)
    lines = rng.normal(size=(13, 3))
    witness = np.concatenate(list(s.intersections(lines)))

    def signs(points):
        full = (points > 1e-10).all(1)
        return set(map(tuple, points[full] @ lines.T > 0))

    assert signs(rng.dirichlet(np.ones(3), size=16000)) <= signs(witness)


def test_order_cells():
    rng = np.random.default_rng(11)
    y = np.arange(6)
    p = SimpleNamespace(
        y=y,
        live=y >= 0,
        before=1 / (y + 1),
        weight=np.ones(6) / 6,
        anchor=-np.tile(np.arange(15), (6, 1)) * 0.3,
        valid=np.ones((6, 15), bool),
        scores={k: rng.normal(size=(6, 15)) for k in s.ORDER},
        member=rng.random((6, 15)) < 0.5,
    )
    for fixed in (True, False):
        _, score = s.geometry(p, fixed)
        q = np.concatenate([np.eye(3), rng.dirichlet(np.ones(3), size=50)])
        values = [p.weight @ (s.c.grade(p, p.anchor + s.tape(p) @ w, fixed)[0] - p.before) for w in q]
        np.testing.assert_allclose(score(q), values, atol=1e-10)
