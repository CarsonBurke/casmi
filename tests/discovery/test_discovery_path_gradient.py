import numpy as np
import pytest

from casmi import chem
from scripts.discovery import path_gradient as pg


def toy():
    f = np.array([[1, 2, 1, 2, -1], [-1] * 5, [0, 0, 0, 0, 0], [4, 3, 0, 3, 4]])
    x = np.array([[1, -3, 3, 0.5, 2000], [0] * 5, [1, 2, 3, 4, 4], [1, 3, -2, 5, 2]], float)
    q = np.array([[1, 1, -2, 0, 0], [0] * 5, [1, 0, 0, 0, 1], [1, 1, 2, 1, -1]], float)
    return pg.geometry(f), x, q, np.array([1, 5, 2, 0])


def test_derivative_matches_both_conditional_losses():
    g, x, q, j = toy()
    t = pg.answers(g, j)
    np.testing.assert_array_equal(t.rows, [0, 2, 3])
    p = pg.probabilities(g, x)
    z = np.column_stack([q[g.pos], x[g.pos], np.ones(len(g.grp))])
    moment = pg.moments(g, p, z)
    slopes = pg.pressure(moment, t)
    for idx, v in enumerate([q, x, np.ones_like(x)]):
        h = 1e-5
        actual = (pg.loss(pg.probabilities(g, x + h * v), t) - pg.loss(pg.probabilities(g, x - h * v), t)) / (
            2 * h
        )
        np.testing.assert_allclose(slopes[:, idx], actual, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(slopes[1, :, 0], 0, atol=1e-10)


def test_projected_derivatives_are_temperature_orthogonal():
    g, x, q, j = toy()
    t = pg.answers(g, j)
    p = pg.probabilities(g, x)
    z = np.column_stack([q[g.pos], x[g.pos], (2 * q - 7 * x)[g.pos], np.arange(len(g.grp)) ** 2])
    a = pg.moments(g, p, z)
    projected, var = pg.residual(g, p, a, t, pg.pressure(a, t))
    np.testing.assert_allclose(projected[:, :3, :], 0, atol=1e-9)
    np.testing.assert_allclose(var[:3], 0, atol=1e-9)
    assert var[-1, -1] > 1


def test_control_uses_formula_mass_and_survives_underflow():
    g, x, _, j = toy()
    x[0] = [0, -1000, -1, -1000, 1e10]
    x[3] = [0, 0.1, 0.6, -1e3, 0]
    p = pg.probabilities(g, x)
    # The largest individual score is group 0. The strongest group is 4.
    assert g.fkey[p.top[3]] == 4 and p.top[1] == -1
    d = pg.loss(p, pg.answers(g, j))
    assert d[0, 0] > 999
    np.testing.assert_allclose(d[0, 1], np.log(2))
    np.testing.assert_allclose(np.add.reduceat(p.local, g.lo), 1)
    with pytest.raises(ValueError, match="unknown target"):
        pg.answers(g, np.zeros_like(j))


def test_observation_split_does_not_consult_answer():
    g, x, q, _ = toy()
    p0 = pg.probabilities(g, q)
    p = pg.probabilities(g, x)
    fields = dict(
        primary_pressure=np.full_like(x, -3),
        primary_earned=np.full_like(x, 2),
        reliability=np.ones_like(x),
        nscan=np.ones_like(x),
        cuts=x,
        ring_bonds=x,
    )
    peaks = np.zeros((len(x), 2, 14))
    peaks[0, 0, [2, 7]] = 200, -1
    v = np.zeros((5, len(chem.ELEMENTS)))
    v[0, chem.ELEMENT_INDEX["O"]] = 6
    a = pg.moments(g, p, q[g.pos].reshape(-1, 1))
    d = pg.visible(g, p0, p, a, 0, fields, peaks, v)
    np.testing.assert_array_equal(d["low"], [True, False, True, True])
    np.testing.assert_array_equal(d["negative"], [True, False, False, False])
    np.testing.assert_array_equal(d["oxygen"], [False, False, True, False])
