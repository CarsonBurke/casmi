"""Synthetic menu, objective and partition controls for redundant-source omission."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy.special import expit, logsumexp

from scripts.discovery import arbitrate, choice_model
from scripts.discovery import source_mask as model
from scripts.discovery import source_mask_grade as judge


def inputs():
    ids = pl.Series("uid", list("abcdef"))
    # Include a tied second, a cutoff tie, a deep shared identity below the
    # retained prefix, an alias, and one owner each without shared or writer.
    search, writer = [], []
    for i, name in enumerate(ids):
        for j in range(35 + i):
            score = 2 if j in (2, 3) else 26 if 26 <= j <= 28 else j
            search.append((name, f"k{j:02}", -score * 0.05))
        search.append((name, "k00", -100.0))
        if i < 5:
            offers = ["k00", "k02", "k33", "x"][: 4 - (i % 3)] if i < 4 else ["x"]
            writer.extend((name, k, rank) for rank, k in enumerate(offers, 1))
    return (
        ids,
        pl.DataFrame(search, schema=["uid", "mk", "score"], orient="row"),
        pl.DataFrame(writer, schema=["uid", "mk", "writer_rank"], orient="row"),
    )


def design():
    ids, search, writer = inputs()
    keys, d = arbitrate.design(ids, search, writer)
    inverse = np.random.default_rng(45).normal(size=(d.retain.sum(), 4))
    native = inverse[:, :3].copy()
    physical = np.tile(d.base[d.retain, None], (1, 3))
    physical[:, 2] *= 50
    menu, views = model.prepare(d, physical, inverse, native)
    return (ids, search, writer, keys[d.retain], d, physical, inverse), menu, views


def test_each_removal_matches_rebuilding_full_search_including_cutoff_ties():
    (ids, search, writer, keys, d, physical, inverse), menu, views = design()
    n = len(ids)
    np.testing.assert_array_equal(views.removed[n:], np.flatnonzero(menu.x[model.DIRECT][:, 4]))
    assert (views.weight[n - 2 : n] == 1).all()
    np.testing.assert_allclose(np.bincount(views.owner, weights=views.weight), 1)
    assert set(keys[menu.owner == 0]) >= {"k26", "k27", "k28", "k33"}
    assert np.isnan(menu.fallback[menu.owner != n - 1]).all()
    np.testing.assert_array_equal(menu.fallback[menu.owner == n - 1], d.base[d.owner == n - 1][:25])
    for v, drop in enumerate(views.removed):
        i = int(views.owner[v])
        curr = (
            search if drop < 0 else search.filter(~((pl.col("uid") == ids[i]) & (pl.col("mk") == keys[drop])))
        )
        alt_keys, alt = arbitrate.design(ids, curr, writer)
        keep = (alt.owner == i) & alt.retain
        retained = np.flatnonzero(menu.owner == i)
        assert set(alt_keys[keep]) == set(keys[retained])
        idx = {k: j for j, k in enumerate(alt_keys[keep])}
        order = [idx[k] for k in keys[retained]]
        origin = alt.x[keep, :6][order]
        phys = physical.copy()
        if drop >= 0:
            phys[drop] = np.nan
        expected = choice_model.direct(inverse[retained], phys[retained], origin)
        rows = slice(views.start[v], views.start[v] + len(retained))
        np.testing.assert_array_equal(views.slots[rows], retained)
        np.testing.assert_allclose(views.outside[v], alt.outside[i], rtol=0, atol=1e-14)
        np.testing.assert_allclose(views.x[rows, :16], np.c_[origin, expected], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(views.x[rows, 16:], inverse[retained, :3])


def test_no_trace_of_removed_score_even_if_it_was_the_unique_leader():
    (_, _, _, _, d, physical, inverse), _, views = design()
    hidden = views.removed[len(d.start)]
    assert hidden == 0
    raw = d.base.copy()
    raw[0] = 1000
    physical[0] = 800
    changed = replace(d, base=raw)
    _, altered = model.prepare(changed, physical, inverse, inverse[:, :3])
    v = len(d.start)
    removed = slice(views.start[v], views.start[v + 1])
    np.testing.assert_array_equal(views.x[removed], altered.x[removed])
    np.testing.assert_array_equal(views.outside[v], altered.outside[v])
    assert not np.array_equal(views.x[: views.start[1]], altered.x[: views.start[1]])


def test_weighted_likelihood_against_literal_owners_and_numerical_gradient():
    _, _, views = design()
    j = np.array([0, 2, 4, 5])
    x = views.x[: views.start[6]]
    start = views.start[:6]
    outside = views.outside[:6]
    weights = np.array([1, 0.5, 0.3, 0.2, 0.75, 1.0])
    truth = np.zeros(len(x), bool)
    truth[start[j] + j] = True
    fun = model.objective(x, outside, start, truth, weights)
    beta = np.linspace(-0.6, 0.8, 22)
    expected = beta @ beta / 2
    for i, (a, b) in enumerate(zip(start, np.r_[start[1:], len(x)], strict=True)):
        score = np.r_[x[a:b] @ beta[:-3], outside[i] @ beta[-3:]]
        expected += weights[i] * (logsumexp(score) - score[i if i in j else -1])
    loss, grad = fun(beta)
    assert loss == pytest.approx(expected, abs=1e-12)
    numerical = [(fun(beta + h)[0] - fun(beta - h)[0]) / 2e-5 for h in 1e-5 * np.eye(len(beta))]
    np.testing.assert_allclose(grad, numerical, atol=1e-8)
    original = arbitrate.fit(x, outside, start, truth)
    uniform = model.fit(x, outside, start, truth, np.ones(len(start)))
    np.testing.assert_allclose(original, uniform, atol=1e-6)
    truth[1] = True
    with pytest.raises(ValueError):
        model.objective(x, outside, start, truth, weights)


def test_excluded_families_cannot_change_prices_and_correction_uses_fit_menus_only():
    _, menu, views = design()
    truth = np.zeros(len(menu.owner), bool)
    truth[menu.start[[0, 1, 2, 5]]] = True
    families = np.array([0, 1, 0, 2, 3, 4])
    axis = np.array([0, 0, 1, 1, 1, 0])
    active = np.ones(len(families), bool)
    direct, native = {}, {}
    for label in (0, 1):
        held = axis == label
        train = ~np.isin(families, families[held])
        sizes = dict(train=2, test=3, purged=1)
        assert train.sum() == 2
        direct[str(label)] = dict(**sizes, weights={model.DIRECT: np.zeros(19)})
        native[str(label)] = dict(**sizes, weights={model.NATIVE: np.zeros(22)})

    def reader(t):
        return judge.fit_folds(menu, views, t, families, axis, active, direct, native)

    fits, scores, state, _, _ = reader(truth)
    poisoned = truth.copy()
    poisoned[menu.start[[0, 1, 2, 5]]] = False
    changed, other, _, _, _ = reader(poisoned)
    assert changed["0"] == fits["0"]
    assert changed["1"] != fits["1"]
    held = (axis == 0)[menu.owner]
    for arm in model.ARMS:
        np.testing.assert_array_equal(scores[arm][held], other[arm][held])
        assert (state[arm].sum(1) <= 1 + 1e-12).all()
    for fold in fits.values():
        assert fold["effective_owners"] == pytest.approx(2)
        assert fold["train_forecast"][model.NATIVE] == pytest.approx(fold["train_forecast"][model.CORRECTED])
    # An extreme out-of-fold movement changes no training rate correction.
    base = np.zeros(22)
    beta = np.linspace(0.0, 1.0, 22)
    keep = axis == 1
    baseline = model.correct(menu, keep, base, beta)
    menu.x[model.MASKED][held, 16:] += 500
    np.testing.assert_array_equal(baseline, model.correct(menu, keep, base, beta))
    assert np.isfinite(expit(model.masses(menu, model.MASKED, beta)[0])).all()
