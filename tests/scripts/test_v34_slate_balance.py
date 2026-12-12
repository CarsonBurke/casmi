import numpy as np
import pytest

from scripts.v34 import slate_balance_fit as fit


def test_temperature_is_weighted_and_preserves_sign():
    margin = np.array([2.0, -2.0])
    weights = np.array([4.0, 1.0])
    assert fit.temperature(margin, weights) == pytest.approx(np.log(4) / 2)
    assert fit.temperature(margin / 10, weights) == pytest.approx(np.log(4) * 5)


@pytest.mark.parametrize("m", [[0, 0], [1, 2], [-1, 0.2], [1, np.nan]])
def test_no_fictitious_or_sign_changing_calibration(m):
    with pytest.raises(ValueError, match="interior"):
        fit.temperature(np.array(m), np.ones(2))


def test_excluded_pairs_also_excluded_from_scales(monkeypatch):
    x = np.column_stack([np.arange(1, 9), np.arange(8) == 0]).astype(float)
    folds = np.arange(1, 5)
    weight = 10.0 * folds
    calls = []

    def capture(arm, raw, z, w):
        k = len(calls) + 1
        train = x[np.repeat(folds != k, 2)]
        np.testing.assert_array_equal(w, weight[folds != k])
        np.testing.assert_array_equal(raw, train[:, 0])
        scale = np.sqrt(np.mean(train**2, axis=0))
        np.testing.assert_array_equal(z, train / np.where(scale, scale, 1.0))
        assert arm == "balance"
        calls.append(k)
        return {"beta": [0.0, 1.0], "steps": k}

    monkeypatch.setattr(fit.rb, "fit_arm", capture)
    signed, steps = fit.crossfit(x, folds, weight)
    np.testing.assert_array_equal(signed, [2, -2, 3, -4, 5, -6, 7, -8])
    assert list(steps.values()) == calls == [1, 2, 3, 4]


def test_malformed_pairing_or_nontraining_fold_rejected():
    with pytest.raises(ValueError, match="roles"):
        fit.crossfit(np.ones((10, 2)), np.arange(5), np.ones(5))
    with pytest.raises(ValueError, match="roles"):
        fit.crossfit(np.ones((7, 2)), np.arange(1, 5), np.ones(4))


def test_per_scan_least_squares_and_order_invariance():
    from scripts.v34.slate_balance import readout

    # Only antisymmetric margins are needed. Coordinates two and three have
    # cyclic discrepancies, so a pairwise win count gives a different answer.
    edges = np.array([[8, -2, -3], [1, 8, 4], [4, 4, -8]], dtype=float)
    left, right = np.triu_indices(3, k=1)
    incidence = np.eye(3)[left] - np.eye(3)[right]
    raw = np.array([-1.0, 2.0, -1.0])
    beta = np.array([-0.5, 1.0, 0.25])
    multiplier = 2.3
    margin = multiplier * (incidence @ raw + edges @ beta)
    expected = np.linalg.lstsq(incidence, margin, rcond=None)[0]
    z = incidence.T @ edges / 3
    for order in (np.arange(3), np.array([1, 0, 2])):
        scores = readout(
            raw[order], z[order], beta, np.repeat(0, 3), np.arange(4), order.argsort(), multiplier
        )
        np.testing.assert_allclose(scores, expected, atol=1e-12)
        np.testing.assert_allclose(incidence.T @ (incidence @ scores - margin), 0, atol=1e-12)


def test_two_candidates_recover_original_margin_and_multi_scan_mean():
    from scripts.v34.slate_balance import readout

    raw = np.array([3.0, -3.0, -1.0, 1.0, 0.0])
    z = np.array([0.5, -0.5, 2.0, -2.0, 0.0])[:, None]
    values = readout(
        raw,
        z,
        np.array([-1.0]),
        np.array([6, 6, 9, 9, 20]),
        np.array([0, 0, 2, 4, 5, 5]),
        np.array([2, 0, 1, 3, 4]),
        3.0,
    )
    # Two scans give +5 and -6. A singleton carries zero centered evidence.
    np.testing.assert_allclose(values, [np.nan, -0.75, 0.75, 0.0, np.nan])
    assert values[1] - values[2] == 3 * (5 - 6) / 2


@pytest.mark.parametrize("delta", [np.nan, 1.0])
def test_bad_gauge_cannot_cancel_across_scans(delta):
    from scripts.v34.slate_balance import readout

    raw = np.array([delta, 0.0, -delta, 0.0])
    with pytest.raises(ValueError, match="uncentered"):
        readout(raw, np.zeros((4, 1)), np.ones(1), np.array([2, 2, 3, 3]), np.arange(5), np.arange(4), 1)


def test_reject_tampering_before_reading_other_artifacts(monkeypatch, tmp_path):
    from scripts.v34 import slate_balance as sb

    monkeypatch.setattr(sb, "MODEL", tmp_path)
    path = tmp_path / "receipt.json"
    path.write_text('{"projection": "other"}')
    sha = sb.digest(path)
    with pytest.raises(ValueError, match="wrong development"):
        sb.issue(sha)
    path.write_text('{"projection": "modified"}')
    with pytest.raises(ValueError, match="changed receipt"):
        sb.issue(sha)


def test_old_empty_observations_and_opposing_component_drift():
    from scripts.v34 import slate_balance_drift as audit

    prior = np.array([1.0, 0.0, -0.5, 2.0, 0.0])
    drift = np.array([-2.0, 8.0, 1.0, -1.0, -3.0])
    result = audit.compare(
        prior,
        prior + drift,
        {"a": 2 * drift, "b": -drift},
        prior == 0,
        np.array([0, 2, 4, 5]),
    )
    assert result["votes"]["reversed"] == 2
    assert result["votes"]["changed"] == 3
    assert result["votes"]["ties"] == 2
    assert result["duels"]["reversed"] == result["duels"]["changed"] == 1
    assert result["duels"]["ties"] == 1
    assert result["duels"]["share"] == {"a": 2, "b": -1}


def test_drift_terms_and_tolerance():
    from scripts.v34 import slate_balance_drift as audit

    assert audit.groups(
        [
            "raw",
            "evidence.unique.water",
            "conditional.unique.imbalance",
            "conditional.shared.res",
            "conditional.shared.cos",
            "conditional.cos_sqrt",
        ]
    ).tolist() == ["global", "evidence", "unique", "shared", "cosine", "cosine"]
    with pytest.raises(ValueError, match="close"):
        audit.drift(np.array([1.0]), np.array([-1.0]), {"a": np.array([0.0])})
    result = audit.drift(np.array([1e-14]), np.array([-1e-14]), {"a": np.array([0.0])})
    assert result["ties"] == 1
    assert result["changed"] == result["reversed"] == 0
    assert result["share"] is None
