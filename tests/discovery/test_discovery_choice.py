import numpy as np
import polars as pl
import pytest

from scripts.discovery import arbitrate as base
from scripts.discovery import choice_model as model
from scripts.discovery import choice_observations as obs


def fixture():
    ids = pl.Series("uid", list("abcdef"))
    search = pl.DataFrame(
        {"uid": np.repeat(ids.to_numpy(), 2), "mk": ["A", "B"] * 6, "score": [1.0, 0.0] * 6}
    )
    writer = pl.DataFrame(
        {"uid": np.repeat(ids.to_numpy(), 2), "mk": ["B", "Z"] * 6, "writer_rank": [2, 1] * 6}
    )
    keys, d = base.design(ids, search, writer)
    x = np.tile([[0.0, 1.0, 2.0], [-2.0, 0.0, 1.0], [np.nan] * 3], (6, 1))
    direct = np.tile([[0.2, 0.4, 12, 0.6], [0.05, 0.2, 3, 0.2], [0.3, 0.75, 17, 0.8]], (6, 1))
    projected = dict(direct=direct, intersection=np.tile([2, 1, 3], 6), union=np.tile([5, 7, 6], 6))
    return d, keys, x, projected


def test_fingerprint_geometry_and_inverse_scores():
    fp = np.array(
        [[192, 0, 0, 0, 0, 0, 0, 0], [128, 0, 0, 0, 0, 0, 0, 0], [32, 0, 0, 0, 0, 0, 0, 0]], np.uint8
    )
    shared, total = obs.overlap(fp)
    assert shared.tolist() == [1, 0, 0] and total.tolist() == [2, 3, 2]
    enc = dict(
        mol_m2_weight_t=np.eye(64),
        mol_bias=np.zeros(64),
        z_spec=np.eye(64),
        z_rank=np.ones((1, 64)),
        tau_joint=[2],
        nb_coeff=[1],
    )
    direct = obs.inverse(fp, 0, enc)
    np.testing.assert_allclose(direct[:, 0], [2**0.5 + 2, 3, 1])
    t, b = model.relations(direct, shared, total)
    np.testing.assert_allclose(t, [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]])
    np.testing.assert_allclose(b, -b.T)
    assert b[0, 1] > 0 and b[1, 2] == 0
    with pytest.raises(ValueError):
        model.relations(direct, shared, np.zeros(3))


def test_rival_summaries_are_candidate_equivariant_and_respond_to_a_competitor():
    d, _, x, p = fixture()
    k, b = model.relations(p["direct"][:3], p["intersection"][:3], p["union"][:3])

    def compute(order, writer):
        return model.interactions(
            (k[order][:, order], b[order][:, order]), 0.5, d.base[order], writer[order], d.x[order]
        )

    expected = compute(np.arange(3), d.writer)
    perm = np.array([2, 0, 1])
    np.testing.assert_allclose(compute(perm, d.writer), expected[perm], atol=1e-14)
    changed = compute(np.arange(3), np.array([np.nan, 1.0, 0.5]))
    assert changed[0, 1] != expected[0, 1]
    m = model.menus(d, x, p)
    assert np.all(m.x["protected"][::3, 6:] == 0.0)
    assert np.any(m.x["competitors"][::3, 6:] != 0.0)


def test_ordinal_control_and_candidate_alignment():
    d, _, x, p = fixture()
    before = model.menus(d, x, p)
    d.base[::3] += 3
    d.x[1::3, 1] = -np.log1p(4)
    d.outside[:, 1] = np.log1p(4)
    after = model.menus(d, x, p)
    for arm in ("weak_global", "weak_competitors"):
        np.testing.assert_array_equal(before.x[arm], after.x[arm])
        np.testing.assert_array_equal(before.outside[arm], after.outside[arm])
    assert not np.array_equal(before.x["competitors"], after.x["competitors"])
    with pytest.raises(ValueError):
        model.menus(d, x, {**p, "union": np.append(p["union"], 1)})
    x[0, 2] = np.nan
    with pytest.raises(ValueError):
        model.menus(d, x, p)


def test_crossfit_excludes_relatives_and_unchanged_control():
    d, keys, x, p = fixture()
    menu = model.menus(d, x, p)
    truth = keys == np.array(list("AZBBZN"))[d.owner]
    family = np.array([1, 2, 2, 3, 4, 5])
    folds = np.repeat(np.arange(3), 2)
    active = np.ones(6, bool)
    rr, trained = model.crossfit(menu, truth, family, folds, active)
    scores, _ = base.crossfit(d, truth, family, folds, gate=False)
    np.testing.assert_allclose(rr["global"], d.judge(truth, scores)[0])
    altered = truth.copy()
    altered[d.owner <= 2] = False
    _, other = model.crossfit(menu, altered, family, folds, active)
    assert trained["0"] == other["0"]
    assert all(row[-1] == 0 for row in rr.values())
    retained, refit = model.crossfit(menu, truth, family, folds, family != 2)
    assert all(len(r) == 4 for r in retained.values())
    assert refit["0"]["purged"] == 0


def test_rank_accounting_averages_replacement_order_and_counts_misses():
    from scripts.discovery.choice_attribution import attribute

    old = np.zeros((2, 3, 3), int)
    new = old.copy()
    old[0, 0, 0] = 1
    old[0, 0, 2] = 1
    new[1, 1, 1] = 1
    new[0, 2, 2] = 1
    delta, effects = attribute(old, new, np.array([True, True, False]))
    np.testing.assert_allclose(delta, [2 / 3, -0.25, 0.0])
    np.testing.assert_allclose(effects, [[1 / 3, 0, 1 / 3], [0, -0.25, 0], [0, 0, 0]])
