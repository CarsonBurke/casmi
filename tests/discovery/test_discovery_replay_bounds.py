import itertools

import numpy as np
import pytest

from scripts.discovery.replay_bounds import intervals


def test_stationary_bounds_enclose_full_permutation_enumeration_and_partial_wraps():
    # Six non-target rows. Two fresh observations per pass, followed by exact repeats.
    x = np.array([5.0, 2.0, 1.0, 0.5, 0.2, 0.1])
    t = 3.0
    visits = 5
    full, bounds = intervals(t, x[0], x[1:].sum(), len(x), visits=visits, packet=2)
    assert full[0] == pytest.approx(5 / (t + x.sum()))
    runs = []
    for perm in itertools.permutations(range(len(x))):
        seen = set()
        trajectory = []
        for j in range(visits):
            now = {perm[(2 * j + i) % len(x)] for i in range(2)}
            fresh = now - seen
            exact = now & seen
            if seen:
                exact.add(min(seen))
            remaining = seen - exact
            known = x[list(exact)].sum()
            w = (len(x) - len(seen)) / max(1, len(fresh))
            fresh_mass = w * x[list(fresh)].sum()
            num = x[0] * ((0 in exact) + w * (0 in fresh))
            charges = [len(remaining) * x[i] for i in remaining] or [0.0]
            g = num / (t + known + fresh_mass + np.array(charges))
            trajectory.append([g.mean(), (g * g).mean()])
            seen.update(now)
        runs.append(trajectory)
    expected = np.mean(runs, axis=0).T
    assert (expected >= bounds[::2, 0] - 1e-11).all()
    assert (expected <= bounds[1::2, 0] + 1e-11).all()


def test_full_census_intervals_are_exact_even_for_one_rival():
    full, r = intervals([3, 1], [4, 1], [0, 0.4], [1, 4], visits=3, packet=4)
    for i in range(4):
        np.testing.assert_allclose(r[i], np.repeat(full[:, None] ** (1 + i // 2), 3, axis=1))
