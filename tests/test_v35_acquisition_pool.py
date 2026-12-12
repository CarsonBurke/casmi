"""Synthetic independent likelihood, native pre-mean axes and score calibration."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from scipy.special import log_softmax, softmax

from casmi.usage import Scope, process
from casmi.v34 import serving
from casmi.v35 import grid
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v35 import acquisition_pool as pool
from scripts.v35 import live_model

TRUE = pool.Model(2.0, 0.25, 0.50, 0.75, 0.50)
LAYOUTS = {
    "single": [(0, 20)],
    "distinct": [(i, 20) for i in range(4)],
    "balanced": [(i, e) for i in range(2) for e in (20, 30) for _ in range(2)],
    "unbalanced": [(0, 20)] * 7 + [(1, 20)],
}


def acquisitions(layout):
    return [
        pool.Acquisition(str(i), (i + 1).to_bytes(4), (0, channel, 1), (float(dose),))
        for i, (channel, dose) in enumerate(layout)
    ]


def covariance(scans, model):
    """Literal Gaussian covariance, including singular exact copies."""
    return np.array(
        [
            [
                model.owner
                + model.channel * (a.channel == b.channel)
                + model.dose * (a.channel == b.channel and a.dose == b.dose)
                + model.noise * (a.payload == b.payload)
                for b in scans
            ]
            for a in scans
        ]
    )


def dense_logp(scores, scans, model):
    # Drop the redundant final candidate coordinate. Evaluate all Gaussian
    # quadratic forms directly, independent of the hierarchical precision code.
    k = scores.shape[-1]
    p = np.eye(k) - 1 / k
    cov = np.kron(covariance(scans, model), p[:-1, :-1])
    err = ((scores @ p)[None, :, :-1] - model.signal * p[:, None, :-1]).reshape(k, -1)
    precision = np.linalg.pinv(cov, hermitian=True)
    result = -0.5 * np.sum((err @ precision) * err, axis=1)
    return result - result.mean()


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS.keys())
def test_exact_joint_likelihood_including_singular_aliases(layout):
    scans = acquisitions(layout)
    x = np.cos(np.arange(len(scans) * 5).reshape(-1, 5))
    design = pool.Design(scans)
    expected = np.linalg.solve(covariance(scans, TRUE), np.ones(len(scans)))
    np.testing.assert_allclose(TRUE.precision(design), expected[design.first], atol=1e-12)
    reference, information = TRUE.likelihood(design, x)
    np.testing.assert_allclose(reference, dense_logp(x, scans, TRUE), atol=1e-12)
    assert information == pytest.approx(TRUE.signal**2 * expected.sum())
    # New scan ID, same physical bytes, and a repeated acquisition ID.
    copies = [replace(scans[0], identity="extra"), *scans, scans[0]]
    y = np.vstack((x[0], x, x[0]))
    pooled, info = TRUE.likelihood(pool.Design(copies), y)
    np.testing.assert_array_equal(pooled, reference)
    assert info == information
    np.testing.assert_allclose(pooled, dense_logp(y, copies, TRUE), atol=1e-12)
    # Candidate and scan permutations, plus arbitrary per-scan additive gauges.
    z = x[::-1, ::-1] + np.arange(len(x))[:, None]
    permuted = TRUE.likelihood(pool.Design(reversed(scans)), z)[0]
    np.testing.assert_allclose(permuted, reference[::-1], atol=1e-12)


def test_repeat_precision_saturates_and_independence_is_recovered_at_zero_covariance():
    scans = acquisitions([(0, 10)] * 64)
    x = np.linspace(-1, 1, 128).reshape(-1, 2)
    design = pool.Design(scans)
    _, information = TRUE.likelihood(design, x)
    assert information == pytest.approx(4 / (1.5 + 0.5 / len(x)))
    assert information < 4 / 1.5
    independent = pool.Model(2, 0, 0, 0, 2)
    scores, info = independent.likelihood(design, x)
    np.testing.assert_allclose(scores, (x - x.mean(1, keepdims=True)).sum(0), atol=1e-12)
    assert info == 2 * len(x)


def test_packed_copy_detection_and_rejection_of_conflicting_evidence():
    packed = SimpleNamespace(
        kept=np.array([True, False, True]),
        precursor_mz=np.array([210, 0, 210]),
        off=np.array([0, 2, 2, 4]),
        mz=np.array([40.0, 90.0, 40.0, 90.0]),
        w=np.array([0.4, 0.6, 0.4, 0.6]),
        ce=np.array([[30.0, 20.0, 30.0], [np.nan] * 3, [20.0, np.nan, 30.0]]),
        adduct_id=np.ones(3, dtype=int),
        charge=-np.ones(3, dtype=int),
        domain_id=np.zeros(3, dtype=int),
    )
    a, missing, b = pool.measurements(packed, ["a", "b", "c"])
    assert missing is None and a.dose == (20.0, 30.0) and a.channel == (0, 1, -1)
    design = pool.Design([b, a])
    assert len(design.first) == 1 and design.index.tolist() == [0, 0]
    with pytest.raises(ValueError, match="Conflicting logits"):
        TRUE.likelihood(design, np.eye(2))
    with pytest.raises(ValueError, match="Conflicting physical"):
        pool.Design([a, replace(a, payload=b"contradictory")])
    with pytest.raises(ValueError, match="metadata"):
        pool.Design([a, replace(b, dose=())])
    with pytest.raises(ValueError, match="Missing physical"):
        pool.Design([a, missing])
    with pytest.raises(ValueError, match="Incomplete"):
        TRUE.likelihood(design, np.ones((2, 43)))


def test_live_scan_major_block_with_aliases_empty_owner_and_interleaved_slots():
    groups = [[6, 2, 0], [], [3]]
    owner = np.array([0, 2, 0, 1, 2, 0])
    rows = np.array([8, 4, 1, 4, 2, 1])

    class Store:
        status = np.zeros(9, np.int8)

        def __len__(self):
            return len(self.status)

    _, blocks = serving.plan(Store(), SimpleNamespace(kept=np.ones(7, bool)), groups, owner, rows)
    (block,) = blocks
    r, s = np.unique(np.stack([block.rows, block.ids]), axis=1)
    # Scans 2 and 6 are literal copies despite distinct sparse IDs.
    mass = np.where(s == 6, 2, s)
    g = np.column_stack((r * (mass - 1.0), r, mass, r + mass)).astype(np.float32)
    evidence = SimpleNamespace(
        rows=r,
        scan_ids=s,
        off=np.zeros(len(r) + 1, dtype=int),
        obs=np.empty((0, 16), np.float32),
        global_scores=g,
    )
    data, order = grid.project(block, evidence, 7)
    with torch.random.fork_rng(devices=[]):
        models = {arm: PeakCompetition(arm).double().eval() for arm in ARMS}
    with torch.no_grad():
        for m in models.values():
            for p in m.parameters():
                p.zero_()
    logits = live_model.score(models, data, "cpu")
    scans = acquisitions([(0, 10)] * 7)
    scans[6] = replace(scans[2], identity="6")
    args = dict(groups=groups, slot_owner=owner, slot_rows=rows, scans=scans)
    values = logits["full"]
    result = pool.score_block(TRUE, values, block, data["start"], order, **args)
    assert block.slots.tolist() == [0, 2, 5, 3, 1, 4]
    assert result.unique_scans.tolist() == [2, 2, 2, 0, 1, 1]
    assert np.isnan(result.scores[3]) and result.information[3] == 0
    assert result.information[0] == pytest.approx(4 / 1.75)
    assert result.scores[1] == result.scores[2]
    first = dense_logp(values[:4].reshape(2, 2), [scans[0], scans[2]], TRUE)
    second = dense_logp(values[4:6].reshape(1, 2), [scans[3]], TRUE)
    np.testing.assert_allclose(result.scores[[0, 1, 2]], first[[1, 0, 0]], atol=1e-12)
    np.testing.assert_allclose(result.scores[[4, 5]], second[[1, 0]], atol=1e-12)
    assert grid.means(logits, block.off, order)["full"][0] != pytest.approx(result.scores[0])
    with pytest.raises(ValueError, match="Inconsistent scan-major"):
        pool.score_block(TRUE, values, block, data["start"], order[::-1], **args)
    with pytest.raises(ValueError, match="Incomplete slot"):
        pool.score_block(TRUE, values, block, data["start"], order, **{**args, "groups": [[6, 0], [], [3]]})
    with pytest.raises(ValueError, match="Incomplete owner"):
        pool.score_block(
            TRUE,
            values,
            block,
            data["start"],
            order,
            **{**args, "slot_owner": np.r_[owner, 0], "slot_rows": np.r_[rows, 7]},
        )


def sample(rng, n=1024):
    """Generate explicit independent effects, without using the pooling covariance."""
    batches = {}
    for name, layout in LAYOUTS.items():
        k = 6
        labels = rng.integers(0, k, size=n)
        owner = np.eye(k)[labels] * TRUE.signal + rng.normal(size=(n, k)) * np.sqrt(TRUE.owner)
        channels = {
            c: rng.normal(size=(n, k)) * np.sqrt(TRUE.channel) for c in sorted({c for c, _ in layout})
        }
        settings = {d: rng.normal(size=(n, k)) * np.sqrt(TRUE.dose) for d in sorted(set(layout))}
        x = np.stack(
            [
                owner + channels[d[0]] + settings[d] + rng.normal(size=(n, k)) * np.sqrt(TRUE.noise)
                for d in layout
            ],
            axis=1,
        )
        batches[name] = pool.Design(acquisitions(layout)), x, labels
    return batches


def test_unbalanced_owner_moments_equal_pair_by_pair_reference():
    scans = acquisitions([(2, 20), (3, 20), (2, 20), (3, 50), (2, 20), (2, 50)])
    design = pool.Design(scans)
    scores = np.sin(np.arange(48).reshape(2, 6, 4))
    error = design.contrasts(scores)
    observed, n = pool._moments(design, error)
    values = [[] for _ in range(4)]
    for i, a in enumerate(scans):
        for j, b in enumerate(scans):
            relation = 3 if i == j else 0 if a.channel != b.channel else 1 if a.dose != b.dose else 2
            values[relation].append(np.sum(error[:, i] * error[:, j]) / 3)
    np.testing.assert_allclose(observed, [np.mean(v) for v in values], atol=1e-12)
    np.testing.assert_array_equal(n, [2, 2, 2, 2])


def test_fit_cannot_use_missing_choices_or_unidentified_variance():
    training = sample(np.random.default_rng(34), n=8)
    with pytest.raises(ValueError, match="Unidentified"):
        pool.fit([training["single"]])
    design, x, y = training["balanced"]
    with pytest.raises(ValueError, match="integer"):
        pool.fit([(design, x, y - 10)])
    with pytest.raises(ValueError, match="missing answer"):
        pool.fit([(design, x, y + 10)])
    with pytest.raises(ValueError, match="noise"):
        pool.fit([(design, x * 0.0, y)])
    original = pool.fit(training.values())
    augmented = dict(training)
    alias = pool.Design(acquisitions(LAYOUTS["balanced"]) + acquisitions(LAYOUTS["balanced"])[:1])
    augmented["balanced"] = (alias, np.concatenate((x, x[:, :1]), axis=1), y)
    assert pool.fit(augmented.values()) == original


def mean_slope(batches):
    mean = np.concatenate([x.mean(axis=1) for _, x, _ in batches])
    answer = np.concatenate([y for _, _, y in batches])
    selected = mean[np.arange(len(answer)), answer]

    def gradient(value):
        return ((softmax(value * mean, axis=1) * mean).sum(axis=1) - selected).mean()

    return brentq(gradient, 0, 100)


def metrics(x, y):
    logp = log_softmax(x, axis=1)
    p = np.exp(logp)
    top = np.argmax(x, axis=1) == y
    confidence = p.max(axis=1)
    gap = np.bincount(np.minimum(9, (10 * confidence).astype(int)), weights=confidence - top)
    brier = np.square(p - np.eye(x.shape[1])[y]).sum(1)
    values = [
        -logp[np.arange(len(y)), y].mean(),
        brier.mean(),
        top.mean(),
        confidence.mean(),
        np.abs(gap).sum() / len(y),
    ]
    return np.array(values)


def test_held_synthetic_calibration():
    with Scope() as scope:
        rng = np.random.default_rng(20261211)
        train = sample(rng)
        fitted = pool.fit(train.values())
        slope = mean_slope(train.values())
        print("Synthetic fit", fitted, "calibrated mean slope", slope)
        marginal = fitted.signal / (fitted.owner + fitted.channel + fitted.dose + fitted.noise)
        predictions, labels = [], []
        for name, (design, x, y) in sample(rng).items():
            mean = x.mean(axis=1)
            logits = {
                "joint": fitted.likelihood(design, x)[0],
                "oracle": TRUE.likelihood(design, x)[0],
                "independent": marginal * x.sum(axis=1),
                "mean": marginal * mean,
                "calibrated_mean": slope * mean,
            }
            predictions.append(logits)
            labels.append(y)
            report = {k: metrics(v, y) for k, v in logits.items()}
            print(name, {k: v.round(6).tolist() for k, v in report.items()})
            np.testing.assert_allclose(
                logits["joint"][:2], np.stack([fitted.likelihood(design, row)[0] for row in x[:2]])
            )
            if name == "unbalanced":
                assert report["joint"][0] < report["independent"][0]
                assert report["joint"][2] > report["mean"][2]
        all_metrics = {
            k: metrics(np.concatenate([p[k] for p in predictions]), np.concatenate(labels))
            for k in predictions[0]
        }
        print("all", {k: v.round(6).tolist() for k, v in all_metrics.items()})
        assert abs(all_metrics["joint"][0] - all_metrics["oracle"][0]) < 0.02
    print("Costs", process(), scope.report())
