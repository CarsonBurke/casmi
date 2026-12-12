"""Fixtures for prediction-only likelihood substitution, independent of any CASMI panel."""

import numpy as np
import pytest

from scripts.v35 import likelihood_proxy as lp


def example():
    rng = np.random.default_rng(45)
    owner = np.repeat(np.arange(10), 7)
    x = rng.standard_normal((len(owner), len(lp.FEATURES)))
    x[:, -1] = 1
    target = owner[:, None] + x[:, :1] * np.array([[2.0, -3.0]])
    known = np.arange(len(owner)) % 7 != 6
    shared = np.arange(len(owner)) % 7 < 2
    target[~known] = np.nan
    return owner, x, target, known, shared


def test_hidden_values_cannot_change_any_prediction_or_coefficient():
    owner, x, y, known, shared = example()
    visible = known & ~shared
    old, pars = lp.predict(owner, x, y, visible)
    y[~visible] = [1e8, -1e10]
    new, changed = lp.predict(owner, x, y, visible)
    assert changed == pars
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])
    # Four visible responses per owner. Training excludes two of ten owners.
    assert all(row["n"] == 32 for row in pars.values())
    for key, slope in enumerate([2, -3]):
        assert pars[0]["raw"][0][key] == pytest.approx(slope / 1.01)


def test_intercept_and_adaptation_consume_only_local_visible_responses():
    owner, x, y, known, shared = example()
    visible = known & ~shared
    old, _ = lp.predict(owner, x, y, visible)
    y[owner == 5] *= 31
    changed, _ = lp.predict(owner, x, y, visible)
    for name in old:
        np.testing.assert_array_equal(old[name][owner == 0], changed[name][owner == 0])
    y[owner == 0] += [19, -6]
    shifted, _ = lp.predict(owner, x, y, visible)
    for name in old:
        np.testing.assert_allclose(shifted[name][owner == 0], old[name][owner == 0] + [19, -6])


def test_exhausted_anchor_or_nonfinite_support_fails_closed():
    owner, x, y, known, _ = example()
    with pytest.raises(ValueError, match="without a visible"):
        lp.predict(owner, x, y, known & (owner != 0))
    with pytest.raises(ValueError, match="observed"):
        lp.predict(owner, x, y, np.ones_like(known))
    with pytest.raises(ValueError, match="without target"):
        lp.hide(owner, x, y, known, np.where(known, -1, 1))


def test_balanced_shards_independent_of_archive_rank_and_crossfit_coverage():
    owner, x, y, known, _ = example()
    keys = np.arange(len(owner)).astype(str)
    k = lp.shards(owner, known, keys)
    order = np.arange(len(owner)).reshape(-1, 7)[:, ::-1].ravel()
    again = lp.shards(owner, known[order], keys[order])
    np.testing.assert_array_equal(k[order], again)
    for group in np.unique(owner):
        assert sorted(np.bincount(k[(owner == group) & known])) == [1, 1, 1, 1, 2]
    preds = lp.hide(owner, x, y, known, k)
    assert np.isnan(preds["mean"][~known]).all()
    for i in np.flatnonzero(known):
        visible = (owner == owner[i]) & (k != k[i]) & known
        np.testing.assert_allclose(preds["mean"][i], y[visible].mean(0))


def test_pair_ties_block_hiding_and_likelihood_leaders():
    owner = np.array([0, 0, 0, 0, 1, 1, 1])
    formula = np.array([0, 1, 0, 0, 0, 0, 0])
    y = np.array([4.0, 2.0, 3.0, np.nan, 4.0, 4.0, 3.0])
    split = np.array([0, 0, -1, -1, 0, -1, -1])
    known = np.isfinite(y)
    pred = np.where(split == 0, 3.0, np.nan)
    pairs = lp.pairs(owner, formula, known, split)
    assert list(zip(*pairs, strict=True)) == [(0, 2, True), (1, 2, False), (4, 5, True), (4, 6, True)]
    res = lp.compare(owner, y, pred, pred, pairs, {"all": split == 0}, bootstrap=True)["all"]
    assert res["visible_pairs"] == 3 and res["same_pairs"] == 2
    assert res["visible"] == res["same"] == 0.5
    assert res["ci95"]["same"] == [0.5, 0.5]
    top = lp.top(owner, known, split, y, pred)
    assert top["cases"] == top["hidden_leaders"] == 2
    assert top["preserved"] == top["preserved_if_hidden"] == pytest.approx(2 / 3)


def test_provenance_controls_and_nominal_domain_diagnostic():
    from scripts.v35 import likelihood_proxy_read as reader

    owner, x, y, known, shared = example()
    p = dict(
        owner=owner,
        start=np.arange(0, len(owner), 7),
        channel=np.where(shared, 1, np.where(known, 0, 2)),
        formula_id=owner,
    )
    x[:, lp.PHYSICAL.index("sum")] = y[:, 0]
    res = reader.forward_check(p, x, {"nominal": y[:, 0]}, {"multi": shared})["nominal"]
    assert res["exact"] == known.sum()
    assert res["read"]["shared"]["gain"] == 1
    assert res["read"]["shared"]["same"] == 1
    x[~known, lp.PHYSICAL.index("sum")] = -1e5
    ext = reader.observed_range(owner, known, x)
    assert ext["below"][lp.PHYSICAL.index("sum")] == 1
