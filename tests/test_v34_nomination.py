import numpy as np
import polars as pl
import pytest
from scipy.optimize import check_grad
from scipy.special import softmax

from scripts.v34 import nomination
from scripts.v34 import nomination_fit as train
from scripts.v34 import nomination_model as issue


def example(widths=(2, 4, 3), counts=(3, 5, 0)):
    rng = np.random.default_rng(31)
    start = np.r_[0, np.cumsum(widths)]
    n = np.repeat(counts, widths)
    g = rng.normal(size=(n.size, 4)).astype(np.float32)
    obs = rng.random((int(n.sum()), 16)).astype(np.float32)
    obs[:, 0] = (obs[:, 0] > 0.25).astype(float)
    obs[:, 6] = 1 - obs[:, 0]
    obs[:, 4] *= obs[:, 0]
    obs[:, 7] = np.concatenate([np.tile(rng.random(c), k) for k, c in zip(widths, counts, strict=True)])
    obs[:, 14:] = np.repeat(g[:, 1::-1], n, axis=0)
    return start, np.r_[0, np.cumsum(n)], obs, g


def test_complete_and_incremental_alignment():
    p = pl.DataFrame({"cell": [4, 2, 4]})
    start, cand = nomination.nomination_grid(p)
    np.testing.assert_array_equal(start, [0, 4, 8, 10, 12, 16, 20])
    np.testing.assert_array_equal(cand, [0, 1, 4, 5] * 2 + [2, 3] * 2 + [0, 1, 4, 5] * 2)
    inc, fresh = nomination.nomination_grid(p, incremental=True)
    np.testing.assert_array_equal(inc, [0, 2, 4, 4, 4, 6, 8])
    np.testing.assert_array_equal(fresh, [4, 5] * 2 + [0, 1] * 2)


def test_permutation_isolation_and_empty_scan():
    start, off, obs, g = example()
    x = issue.features(start, off, obs, g)
    perm = np.array([1, 0, 4, 5, 3, 2, 8, 6, 7])
    peaks = np.concatenate([np.arange(off[i], off[i + 1])[::-1] for i in perm])
    fresh = issue.features(start, off, obs[peaks], g[perm])
    np.testing.assert_allclose(fresh, x[perm], atol=1e-13)
    one = issue.features(np.array([0, 4]), off[2:7] - off[2], obs[off[2] : off[6]], g[2:6])
    np.testing.assert_allclose(one, x[2:6], atol=1e-13)
    np.testing.assert_array_equal(x[6:, 4:], 0)
    obs[0, 7] += 0.1
    with pytest.raises(ValueError, match="observations"):
        issue.features(start, off, obs, g)


def dense_choice(score, y, q):
    k = len(q)
    law = np.tile(q, (k, 1))
    np.fill_diagonal(law, 0)
    law = law / law.sum(axis=1, keepdims=True) * 0.1
    np.fill_diagonal(law, 0.9)
    return law


@pytest.mark.parametrize("arm", ["complete", "nominee", "selection", "independent"])
def test_exact_marker_marginal_and_gradient(arm):
    rng = np.random.default_rng(7)
    widths = [2, 3, 4, 8]
    start = np.r_[0, np.cumsum(widths)]
    target = start[:-1] + [1, 2, 1, 4]
    slate = train.Choice.make(start, target)
    raw = rng.normal(size=start[-1])
    z = rng.normal(size=len(raw))
    law = train.marker(slate, raw, arm)
    direct = 0
    for a, b, idx in zip(start[:-1], start[1:], target, strict=True):
        y = idx - a
        p = softmax(z[a:b])
        q = 0.1 / (b - a) + 0.9 * softmax(train.TEMPERATURE * raw[a:b])
        biased = dense_choice(p, y, q)
        flat = dense_choice(p, y, np.ones(len(q)))
        if arm == "complete":
            direct -= np.log(p[y])
            continue
        obs = (flat if arm == "independent" else biased)[y]
        assumed = biased if arm == "selection" else flat
        cond = (p[y] * assumed[y]) / (p @ assumed)
        direct -= 0.5 * (np.log(p[y]) + obs @ np.log(cond))
    actual, grad = train.choice_loss(z, slate, law)
    assert actual == pytest.approx(direct, abs=1e-12)
    assert (
        check_grad(
            lambda a: train.choice_loss(a, slate, law)[0], lambda a: train.choice_loss(a, slate, law)[1], z
        )
        < 1e-6
    )
    np.testing.assert_allclose(slate.total(grad), 0, atol=1e-14)


def test_binary_laws_coincide_and_common_offsets_cancel():
    slate = train.Choice.make(np.array([0, 2, 4]), np.array([1, 2]))
    raw = np.array([-200.0, 200.0, 100.0, -100.0])
    s = np.array([1.0, -0.4, 0.0, 0.9])
    base = train.choice_loss(s, slate, train.marker(slate, raw, "independent"))
    for arm in ("nominee", "selection"):
        actual = train.choice_loss(s + [9.0, 9.0, 2.0, 2.0], slate, train.marker(slate, raw, arm))
        assert actual[0] == pytest.approx(base[0], abs=1e-12)
        np.testing.assert_allclose(actual[1], base[1], atol=1e-13)


def test_two_source_with_complete_lists_and_frozen_model(tmp_path):
    frame = pl.DataFrame({"cell": [1, 2, 1]})
    start, candidate = nomination.nomination_grid(frame)
    _, off, obs, g = example(np.diff(start), [2, 2, 3, 1, 1, 1])
    d = {"start": start, "candidate": candidate, "obs": obs, "global": g, "ion_off": off}
    pair = train.pairs(d)
    assert len(pair["obs"]) == 2 * (2 + 2 + 3 + 1 + 1 + 1)
    result = train.fit(pair, ("pair",))
    result.update(train.fit(d, issue.ARMS[2:]))
    fit = {
        "schema": issue.FIT_SCHEMA,
        "issuer": issue.sha(issue.__file__),
        "role": "fit",
        "folds": [1, 2, 3, 4],
        "model": result,
    }
    path = tmp_path / "fit.json"
    sha = train.publish(path, fit)
    model = issue.load(path, sha)
    values = issue.predict(model, start, off, obs, g)
    assert tuple(values) == issue.ARMS
    assert all(a.shape == candidate.shape and np.isfinite(a).all() for a in values.values())
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        issue.load(path, sha)


def test_transfer_layout_and_empty_scan_global_evidence():
    from scripts.v34.nomination_issue import nominees

    start, off, obs, g = example((2, 2, 2), (1, 3, 0))
    x = issue.features(start, off, obs, g)
    dummy = {arm: {"beta": np.ones(x.shape[1]), "scale": np.ones(x.shape[1])} for arm in issue.ARMS[1:]}
    expected = issue.predict(dummy, start, off, obs, g)
    packed = np.concatenate(
        [
            np.stack((obs[a:b], obs[b:c]), axis=1)
            for a, b, c in zip(off[:-2:2], off[1:-1:2], off[2::2], strict=True)
        ]
    )
    values = nominees(dummy, off[::2] // 2, packed, g.reshape(-1, 2, 4))
    for key, row in values.items():
        np.testing.assert_array_equal(row, expected[key][::2] - expected[key][1::2])
    assert values["raw"][-1] != 0


def test_nomination_grade_preserves_untouched_owners():
    from scripts.v34.nomination_transfer import grade

    q = np.arange(16)
    m = q % 2 == 1
    second = q % 4 == 1
    a = 2 * q
    d = dict(
        pairs=np.column_stack((q, a, a + 1)),
        truth=np.column_stack((~second, second)).ravel(),
        start=a,
        masked=m,
        family=q // 2,
        score=np.tile([1.0, 0.0], len(q)),
        prior_rr=np.where(second, 0.5, 1.0),
        weight=np.where(m, 0.15, 0.85) / 8,
    )
    margins = {arm: np.where(second, -3.0, -1.0) for arm in issue.ARMS}
    result = grade(d, q < 2, margins)
    assert result["details"]["selection"]["net"] == pytest.approx(0.15 * 0.5 / 8)
    assert result["details"]["selection_even"]["net"] == pytest.approx((0.15 - 0.85) * 0.5 / 8)
    assert result["contrasts"]["selection - pair"]["delta"] == 0


def test_domain_correction_gather():
    from scripts.v34.nomination_domains import subset

    off, ix = subset(np.array([0, 2, 5, 5, 6, 10]), np.array([False, True, True, False, True]))
    np.testing.assert_array_equal(off, [0, 3, 3, 7])
    np.testing.assert_array_equal(ix, [2, 3, 4, 6, 7, 8, 9])
