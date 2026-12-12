from types import SimpleNamespace

import numpy as np

from scripts.discovery import atom_complement_bound as b


def test_conflicting_wins():
    p = []
    for a in [-1.0, 1.0]:
        # Two possible wins in one slate, prizes cannot skip the first step.
        anchor = np.array([[0, -0.1, -0.2] + [-4.0] * 12])
        score = np.array([[0, 0, 2 * a] + [0.0] * 12])
        p.append(
            SimpleNamespace(
                anchor=anchor,
                live=np.ones(1, bool),
                y=np.array([2]),
                valid=np.ones_like(anchor, bool),
                scores=dict(left=score, right=-score),
                weight=np.ones(1),
                before=np.array([1 / 3]),
            )
        )
    r = b.solve(p, ("left", "right"))
    np.testing.assert_allclose(r["bound"], 0.0, atol=1e-8)
    r = b.solve(p[:1], ("left", "right"))
    np.testing.assert_allclose(r["bound"], 2 / 3, atol=1e-8)
