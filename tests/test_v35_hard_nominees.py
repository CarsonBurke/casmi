import itertools
import json

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import softmax

from scripts.v35 import hard_nominees as issuer
from scripts.v35 import hard_nominees_fit as train
from scripts.v35 import hard_nominees_issue as transfer


def example():
    rng = np.random.default_rng(31)
    start = np.array([0, 2, 6, 12])
    n = np.repeat([0, 5, 3], np.diff(start))
    g = rng.normal(size=(n.size, 4)).astype(np.float32)
    obs = rng.random((n.sum(), 16)).astype(np.float32)
    obs[:, 0] = 1
    obs[:, 6] = 0
    obs[:, 7] = np.r_[np.tile([0.2, 0.1, 0.1, 0.5, 0.1], 4), np.tile([0.05, 0.4, 0.55], 6)]
    obs[:, 14:] = np.repeat(g[:, 1::-1], n, axis=0)
    return start, np.r_[0, np.cumsum(n)], obs, g


def test_exact_leader_preserving_probability_and_ties():
    start = np.array([0, 2, 6, 12, 17])
    x = np.array([0, -1.0004, 4, 4, 0, 2, 1, -0.01, -0.002, 0, -4, -3, 3, 2, 2, 1, 0])
    expected = []
    for a, b in zip(start[:-1], start[1:], strict=True):
        y = np.sort(np.rint(x[a:b] * 1000))[::-1]
        expected.append(
            np.mean([y[0] - max(z) <= 1000 for z in itertools.combinations(y[1:], min(3, b - a - 1))])
        )
    np.testing.assert_allclose(train.probabilities(start, x), expected)
    obs = np.empty((0, 16))
    zero = np.zeros(len(x) + 1, dtype=int)
    p, stable, hard, tail = train.ambiguity(start, zero, obs, x)
    np.testing.assert_allclose(p, stable)
    assert hard.all()
    assert tail[-5:].tolist() == [False, False, False, True, True]


def test_orthogonality_shared_measurements_and_permutation():
    start, off, obs, g = example()
    obs[0, 7] = np.nextafter(obs[0, 7], np.float32(1))
    obs.setflags(write=False)
    model = np.ones(108), np.random.default_rng(9).normal(size=(108, 5))
    delta = train.perturbations(start, off, obs)
    np.testing.assert_allclose(delta.mean(1), 0, atol=1e-15)
    np.testing.assert_array_equal(train.CONTRASTS.T @ train.CONTRASTS, 64 * np.eye(48))
    # .5, .2 and the three tied .1 peaks contribute three signs.
    dot = obs[:5, 3].astype(float) * issuer.shared_weights(start, off, obs)[:5]
    np.testing.assert_allclose(
        delta[2], 0.5 * (train.CONTRASTS[:, :3] @ [dot[3], dot[0], dot[[1, 2, 4]].sum()])
    )
    order = np.array([1, 0, 3, 4, 2, 5, 10, 8, 7, 6, 11, 9])
    peaks = np.concatenate([np.arange(off[i], off[i + 1])[::-1] for i in order])
    np.testing.assert_allclose(train.perturbations(start, off, obs[peaks]), delta[order], atol=1e-13)
    scores = issuer.predict(model, start, off, obs, g)
    fresh = issuer.predict(model, start, off, obs[peaks], g[order])
    for name in issuer.ARMS:
        np.testing.assert_allclose(scores[name][order], fresh[name], atol=1e-12)
    wrong = obs.copy()
    wrong[0, 7] += 0.1
    with pytest.raises(ValueError, match="nonshared"):
        issuer.predict(model, start, off, wrong, g)
    with pytest.raises(TypeError):
        issuer.predict(model, start, off, obs, g, target=np.zeros(3))


def test_tilt_and_matched_placebo():
    width = np.array([2, 2, 2, 4, 4, 6, 8])
    p = np.array([0.0, 0, 1, 1, 0, 1, 0])
    soft = (p + 0.3) / 1.6
    w = train.weights(width, p, soft)
    for mask in (width == 2, width >= 4):
        for weight in w.values():
            assert weight[mask].mean() == pytest.approx(1)
        assert np.average(p[mask], weights=w["gap"][mask]) == pytest.approx(0.8)
        assert np.average(soft[mask], weights=w["stable"][mask]) < 0.8
        np.testing.assert_array_equal(np.sort(w["placebo"][mask]), np.sort(w["stable"][mask]))
    with pytest.raises(ValueError, match="overlap"):
        train.weights(width, p, np.zeros_like(soft))


@pytest.mark.parametrize("censor", [True, False])
def test_tail_likelihood_gradient_and_unchanged_denominator(censor):
    rng = np.random.default_rng(8)
    start = np.array([0, 2, 6, 10, 14])
    target = np.array([0, 5, 9, 11])
    tail = np.array(
        [False, False, False, False, True, True, False, False, False, True, False, False, True, True]
    )
    raw, x, beta = rng.normal(size=14), rng.normal(size=(14, 4)), rng.normal(size=4)
    weights = np.array([1.0, 2.0, 0.5, 0.5])
    slate = train.fit.Choice.make(start, target)
    law = train.Tail.make(slate, tail) if censor else None

    def objective(z):
        return train.objective(z, raw, x, slate, weights, law)

    loss = 0.5 * train.fit.RIDGE * (beta @ beta)
    for a, b, y, w in zip(start[:-1], start[1:], target, weights, strict=True):
        p = softmax((raw + x @ beta)[a:b])
        loss -= w * np.log(p[tail[a:b]].sum() if censor and tail[y] else p[y - a])
    assert objective(beta)[0] == pytest.approx(loss)
    assert check_grad(lambda z: objective(z)[0], lambda z: objective(z)[1], beta) < 2e-6
    if censor:
        slate2 = train.fit.Choice.make(start, np.array([0, 4, 9, 11]))
        cost, grad = train.objective(beta, raw, x, slate2, weights, train.Tail.make(slate2, tail))
        assert cost == pytest.approx(loss)
        np.testing.assert_allclose(grad, objective(beta)[1], atol=1e-14)


def test_frozen_role_arm_order_and_read_only_inference(tmp_path):
    meta = dict(
        schema=issuer.SCHEMA,
        grid_sha=issuer.provenance.FIT,
        model=issuer.slates.MODEL,
        fit_role="fit",
        allow_promotion=False,
        issuer=issuer.digest(issuer.__file__),
        features=issuer.digest(issuer.base.__file__),
        arms=list(issuer.ARMS),
        weights={k: [0.01] * 108 for k in issuer.ARMS},
        scale=[1.0] * 108,
    )
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(meta))
    model = issuer.load(path, issuer.digest(path))
    scores = issuer.predict(model, *example())
    out = transfer.means(scores, np.array([0, 2, 12]), np.arange(12)[::-1])
    np.testing.assert_allclose(
        out["hard_stable"], [scores["stable"][-2:].mean(), scores["stable"][:-2].mean()]
    )
    with pytest.raises(ValueError, match="changed"):
        issuer.load(path, "wrong")
    path.write_text(json.dumps(meta | {"fit_role": "held"}))
    with pytest.raises(ValueError, match="source"):
        issuer.load(path, issuer.digest(path))
