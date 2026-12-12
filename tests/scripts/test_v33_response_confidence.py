import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import logit

from scripts.v33 import response_confidence as job
from scripts.v33 import response_confidence_model as model


def sample():
    rng = np.random.default_rng(111)
    off = np.r_[0, np.cumsum(1 + np.arange(12) % 3)]
    g = rng.normal(size=(12, 2, 4))
    obs = rng.random((off[-1], 2, 16)).astype(np.float32)
    obs[..., (0, 6)] = np.round(obs[..., (0, 6)])
    q = rng.normal(size=(off[-1], 8))
    q[:, 4] = -rng.random(off[-1])
    graph = rng.integers(8, size=(12, 2, 3))
    return g, obs, q, off, graph


@pytest.mark.parametrize("shifted", [True, False])
def test_loss_gradient_and_proper_probability(shifted):
    # Three-to-one likelihood ratio. Marginalizing a favorite independent
    # conditional on the answer must leave the underlying ratio unchanged.
    x = np.asarray([[1.0], [1.0], [1.0], [-1.0]])
    value, derivative = model.loss_grad(np.array([logit(0.75)]), x, np.zeros(1), shifted)
    assert np.isfinite(value)
    assert derivative[0] == pytest.approx(0, abs=1e-12)
    design = np.column_stack((x, [0, 1, 0, 2]))

    def f(w):
        return model.loss_grad(w, design, np.array([2.0, 3.0]), shifted)

    assert check_grad(lambda w: f(w)[0], lambda w: f(w)[1], [1.3, -0.4]) < 1e-6


def test_orientation_and_structure_only_effect():
    data = sample()
    scans = np.arange(12)
    e = job.independent(*data, scans)
    rev = job.independent(*data, scans, reverse=True, chunk=1)
    np.testing.assert_array_equal(e.contrast, -rev.contrast)
    np.testing.assert_array_equal(e.reliability, rev.reliability)
    fitted = model.fit(e, np.where(scans % 2 == 0, 1.0, -1.0))
    tape = job.score(fitted, (*data, scans), np.arange(13) < 12)
    for a in tape.values():
        assert a.shape == (13,) and a[-1] == 0
    # A fixed graph shift must add a constant to every measurement.
    raw, obs, q, off, graph = data
    graph[:, 0, 0] += 1
    altered = job.independent(raw, obs, q, off, graph, scans)
    orig, added = (model.predict(fitted, t) for t in (e, altered))
    for k in model.ARMS:
        diff = added[k] - orig[k]
        np.testing.assert_allclose(diff, diff[0], atol=1e-14)
        if k in ("temperature", "physical"):
            np.testing.assert_array_equal(diff, 0)


def test_permutation_and_companion_omission():
    g, obs, q, off, graph = sample()
    scans = np.arange(0, 12, 2)
    expected = job.independent(g, obs, q, off, graph[scans], scans)
    g[1::2] = np.nan
    excluded = np.repeat(np.arange(12) % 2 == 1, np.diff(off))
    obs[excluded] = q[excluded] = np.nan
    idx = np.concatenate([np.arange(a, b)[::-1] for a, b in zip(off[:-1], off[1:], strict=True)])
    other = job.independent(g, obs[idx], q[idx], off, graph[scans], scans, chunk=1)
    for k in ("contrast", "reliability", "graph"):
        np.testing.assert_allclose(getattr(expected, k), getattr(other, k), atol=1e-12)
    with pytest.raises(ValueError, match="invalid single-scan"):
        job.independent(g, obs, q, off, graph, np.arange(12))


def test_unequal_candidate_priors_and_boundary():
    from scripts.v33.response_confidence_grade import policies, rates, reference

    measured = np.array([[2, -4], [-3, 6]])
    null = reference(measured)
    assert null["nine"] == {"harm": 0.5, "rescue": 0.25}
    # At equality with the 9:1 threshold, the current score remains unchanged.
    evidence = np.array([-model.Z, -model.Z - 1, -model.Z + 1])
    p = policies({"confidence": evidence}, np.full(3, model.Z + 2))
    np.testing.assert_array_equal(p["confidence"] < 0, [False, True, False])
    assert not (p["add_direct"] < 0).any()
    first = np.array([True, True, False])
    assert rates(p["confidence"] < 0, first, ~first) == {"harm": 0.5, "rescue": 0.0}


def test_shift_decomposition_preserves_utility_and_conditional_rates():
    from scripts.v33.response_confidence_grade import decompose

    rates = {
        "near": {"harm": 0.1, "rescue": 0.7},
        "single": {"harm": 0.2, "rescue": 0.65},
        "duel": {"harm": 0.15, "rescue": 0.65},
    }
    d = decompose(rates, exposure=0.08, opportunity=0.02, actual=-0.002)
    assert d["net"]["near"] == pytest.approx(0.006)
    assert d["condition_change"] == pytest.approx(-0.009)
    assert d["pooling_change"] == pytest.approx(0.004)
    assert d["value_covariance"] == pytest.approx(-0.003)
    assert d["net"]["weighted"] == -0.002


def test_family_grade_keeps_unswapped_population():
    from scripts.v33.response_confidence_grade import OFFSETS, grade_slots, policies, reference

    idx = np.arange(12)
    starts = 2 * idx
    masked = idx % 2 == 1
    second = idx % 4 == 1
    fixed = dict(
        pairs=np.column_stack((idx, starts, starts + 1)),
        truth=np.column_stack((~second, second)).ravel(),
        start=starts,
        masked=masked,
        family=idx // 2,
        score=np.tile([1.0, 0.0], len(idx)),
        prior_rr=np.where(second, 0.5, 1.0),
        weight=np.where(masked, 0.15, 0.85) / 6,
    )
    evidence = np.full(len(idx), -5.0)
    decision = policies({"confidence": evidence}, np.ones(len(idx)))
    single = {k: np.ones(len(idx)) for k in OFFSETS}
    null = reference(np.array([[1, -1]]))
    ref = {k: {"results": {"confidence": {"null": null}}} for k in ("near", "all")}
    row = grade_slots(fixed, idx < 2, decision, single, ref)
    actual = row["details"]["confidence"]
    assert actual["wrong_flips"] == actual["correct_flips"] == 1
    assert actual["net"] == pytest.approx((-0.85 + 0.15) * 0.5 / 6)


def test_conditional_bootstrap_weights_families_and_near_components():
    from scripts.v33.response_confidence_shift import estimate

    fav = np.array([True, False, True, False])
    # One family, one near component. Frequencies are fixed within each draw.
    result = estimate(
        np.array([0.2, 0.3, 0.8, 0.1]),
        np.zeros(4),
        np.full(4, model.Z),
        fav,
        np.zeros(4),
        np.array([[4, -4], [-3, -3]]),
        np.ones(2),
        draws=20,
    )
    d = result["estimates"]
    assert d["harm"]["value"] == pytest.approx(0.5)
    np.testing.assert_allclose(d["excess_harm"]["ci95"], [0.25, 0.25])
    np.testing.assert_allclose(d["excess_rescue"]["ci95"], [-0.55, -0.55])
    np.testing.assert_equal(d["nll_vs_prior"]["ci95"], [0, 0])
