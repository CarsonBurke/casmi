from types import SimpleNamespace

import numpy as np

from scripts.discovery import regate_mechanism as study
from scripts.discovery import regate_mechanism_terms as terms


def sample():
    groups = np.array([[2, 1, 2, 1], [3, -1, 7, -1], [-1, -1, -1, -1], [1, 1, 1, 1]])
    native = np.where(groups >= 0, np.arange(16, dtype=np.float32).reshape(4, 4), 0)
    row = SimpleNamespace(groups=groups, native=native, scores=native.astype(float) * 0.45, valid=groups >= 0)
    menu = study.trial.prior.menu(row, native * (-0.03))
    first = np.where(row.valid, 2 - np.square(native % 4), 0).astype(np.float32)
    second = np.where(row.valid, np.sin(native) * 5, 0).astype(np.float32)
    old = [0.5, 0.3, 0]
    new = [0.7, 0.2, 0]
    prices = {
        k: study.trial.prior.corrected(menu, inc, config)[0]
        for k, inc, config in (("old", first, old), ("fixed", second, old), ("actual", second, new))
    }
    return row, menu, first, second, old, new, prices


def test_formula_and_structure_terms_and_anchored_scores():
    row, m, a, b, q, r, prices = sample()
    g, axes, out, _ = study.describe(row.scores, m, a, b, q, r, prices)
    assert not out["anchor"][~row.valid].any()
    for key, values in axes.items():
        np.testing.assert_allclose(values.scores(g), out[key], atol=1e-12)
        assert np.all(values.formula["dispersion"] >= -1e-12)
        np.testing.assert_allclose(g.structure.mean(values.structure["physical"]), 0, atol=1e-12)
        intended = prices[key][g.cells]
        np.testing.assert_allclose(sum(values.formula.values()), g.structure.total(intended))
    np.testing.assert_allclose(
        g.structure.total(out["absolute"][g.cells]) - g.structure.total(out["old"][g.cells]),
        g.structure.mean((out["absolute"] - out["old"])[g.cells]),
        atol=1e-12,
    )


def test_integrated_effects_and_physical_slope():
    row, m, a, b, q, r, prices = sample()
    g, axes, out, _ = study.describe(row.scores, m, a, b, q, r, prices)
    slot = np.array([2, 0, 4, 3])
    owners, levels, summary = terms.measure(g, axes, slot)
    np.testing.assert_array_equal(owners, [0, 1, 3])
    np.testing.assert_array_equal(levels["structure"]["rivals"]["old"][0], [True, False, True])
    np.testing.assert_array_equal(levels["formula"]["rivals"]["old"][0], [True, True, False])
    for name, fields in levels.items():
        models = fields["stages"]
        fs = fields["attribution"]
        for k in ("fixed", "actual"):
            np.testing.assert_allclose(
                sum(fs[k].values()), models[k]["nll"] - models["old"]["nll"], atol=1e-9
            )
            assert summary[name][k]["residual"] < 1e-9
        assert not fs["fixed"]["discount"].any()

    def loss(t):
        p = study.basis(g, row.scores, m, a.astype(float) * t, q).scores(g)
        return g.owner.total(p[g.cells]) - p[owners, slot[owners]]

    analytic = sum(z["stages"]["old"]["slope_physical"] for z in levels.values())
    np.testing.assert_allclose((loss(1 + 1e-5) - loss(1 - 1e-5)) / 2e-5, analytic, atol=1e-8)


def test_large_displacement_requires_quadrature_refinement():
    g = study.geometry.Segments.make(np.array([0, 2]), 3)
    first = np.array([-18.0, 0, 2])
    second = np.array([15.0, 0, 4])
    p, doc = terms.integrate(g, first, second)
    assert doc["terms"] > 8 and doc["residual"] < 1e-9
    np.testing.assert_allclose(np.add.reduceat(p, g.starts), 1, atol=1e-12)
