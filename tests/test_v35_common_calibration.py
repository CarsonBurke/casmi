"""Numerical recovery and rejection checks with no archive reads."""

import numpy as np
import pytest

from scripts.v35 import common_calibration as cal


def test_regime_boundary_and_nonmh_precedence():
    scan_owner = np.array([3, 1, 2, 0, 0, 3])
    values = np.array([600, np.nan, 550.0, 548.0, 551.0, np.nan])
    np.testing.assert_array_equal(cal.regimes(scan_owner, values, 4), [0, 1, 2, 2])
    with pytest.raises(ValueError, match="mass"):
        cal.regimes(scan_owner, -values, 4)


def test_six_terms_correct_presence_clipping_and_orientation():
    raw = np.array([1.0, -4.0, 3.0])
    forward = np.array(
        [
            [5.0, 5.0, 5.0, np.nan],
            [-30.0, 2.0, np.nan, -7.0],
            [42.0, 10.0, 34.0, 45.0],
        ]
    )
    x = cal.design(raw, forward, np.arange(3))
    np.testing.assert_array_equal(x, [[1, 0, 0, 0, 0, 0], [0, -4, 0, 20, 0, 20], [0, 0, 3, -20, -8, 3]])
    weights = np.array([[1.0, 2.0, 3.0, 0.25, 0.0, 0.5], [1.0, 1.0, 3.0, 0.0, 0.75, 0.5]])
    np.testing.assert_array_equal(cal.apply(x, np.array([0, 0, 1]), weights), [1.0, 7.0, 4.5])
    with pytest.raises(ValueError, match="MH"):
        cal.design(raw, forward, np.array([0, 1, 1]))
    with pytest.raises(ValueError, match="calibration"):
        cal.apply(x, np.array([0, 0, -1]), weights)


def test_missing_measurements_never_become_neutral_evidence():
    forward = np.array([[4.0, 4.0, np.nan, np.nan]])
    with pytest.raises(ValueError, match="Forward"):
        cal.design(np.ones(1), forward, np.array([1]))
    forward[0, 3] = 4.0
    with pytest.raises(ValueError, match="E"):
        cal.design(np.array([np.nan]), forward, np.array([1]))


def test_holds_detect_wrong_fold_or_unidentified_map():
    rng = np.random.default_rng(7)
    f = np.repeat(np.arange(5), 48)
    use = np.arange(len(f)) % 2 == 0
    x = rng.normal(size=(len(f), 6))
    expected = rng.normal(size=(5, 6))
    old = np.array([features @ expected[fold] for features, fold in zip(x, f, strict=True)])
    recovered, _, delta = cal.invert(x, old, f, use)
    np.testing.assert_allclose(recovered, expected, atol=1e-12)
    assert delta < 1e-12
    old[-1] += 0.001
    with pytest.raises(ValueError, match="inconsistent"):
        cal.invert(x, old, f, use)
    x[:, 4] = x[:, 3]
    with pytest.raises(ValueError, match="unidentified"):
        cal.invert(x, old, f, use)


def test_recover_regimes_without_reassigning_acquisition():
    rng = np.random.default_rng(72)
    n = 24
    fold = np.zeros(n, int)
    train = np.arange(n) % 2 == 0
    owner = np.repeat(np.arange(n), 7)
    observed = np.repeat(np.arange(3), 8)
    historical = observed.copy()
    historical[[1, 4]] = 2
    theta = np.array([[0.65, 0.3, 0.15, 0.34, -0.54, 0.9]])
    raw = rng.normal(size=len(owner))
    x = rng.normal(size=(len(owner), 6))
    x[:, :3] = 0
    x[np.arange(len(x)), observed[owner]] = raw
    y = raw * theta[0, historical[owner]] + x[:, 3:] @ theta[0, 3:]
    exclusive = np.arange(len(owner)) % 7 < 5
    recovered, diag, delta, audit = cal.isolate(x, y, owner, fold, train, observed, exclusive, 1)
    assert audit["owner_disagreements"] == 2
    assert audit["slot_disagreements"] == 14
    assert diag[0]["recovered"] == 55 and delta < 1e-10
    np.testing.assert_allclose(recovered, theta)
    np.testing.assert_array_equal(observed, np.repeat(np.arange(3), 8))
    y[-1] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        cal.isolate(x, y, owner, fold, train, observed, exclusive, 1)


def test_reconstruct_adduct_summaries_and_absences():
    from scripts.v35 import common_calibration_issue as issue

    x = np.array([4.0, -3.0, 1.0, 0.0, 2.0])
    mh = np.array([True, False, True, False, True])
    out = issue.aggregate(x, np.array([0, 3, 4]), mh)
    np.testing.assert_allclose(
        out, [[2.0, 4.0, 2.5, -3.0], [0.0, 0.0, np.nan, 0.0], [2.0, 2.0, 2.0, np.nan]], equal_nan=True
    )
    with pytest.raises(ValueError, match="partial"):
        issue.aggregate(x, np.array([1]), mh)


def test_full_read_and_hybrid_read_are_distinct_and_exclude_writer_only():
    from scripts.v35 import common_calibration_issue as issue

    p = dict(
        start=np.array([0, 3]),
        owner=np.array([0, 0, 0, 1, 1]),
        formula_id=np.array([0, 0, 0, 1, 1]),
        channel=np.array([0, 1, 2, 1, 0]),
        generated=np.array([False, True, True, False, False]),
        ll_E=np.array([2.0, 3.0, 0.0, 1.0, 2.0]),
    )
    new = np.array([-3.0, -2.0, 99.0, 3.0, 3.0])
    res = issue.comparison(p, new)
    assert res["all"]["n"] == 4
    assert res["same"] == res["pairs"] == res["near"] == {"n": 2, "credit": 1.5, "rate": 0.75}
    assert res["leader"]["credit"] == 1.5 and res["leader"]["shared_credit"] == 1
    assert res["replace_shared_only"]["preserved_if_hidden"] == 0


def test_invalid_calibrated_output_shape_and_fields():
    from scripts.v35 import common_calibration_issue as issue

    output = dict(ll_E=np.ones(3), full_ll_E=np.ones(3))
    issue.validate(output, 3)
    with pytest.raises(ValueError, match="invalid"):
        issue.validate(output | dict(extra=np.ones(3)), 3)
    with pytest.raises(ValueError, match="invalid"):
        issue.validate(output, 2)


def test_net_movement_is_conserved_and_tie_neutral():
    from scripts.v35.common_calibration_check import audit

    owner = np.array([0, 0, 1, 1, 2, 2])
    writer = np.array([True, False, True, False, True, False])
    x = np.array([-2.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    # Only the maximum contributes. The two tied top scores on owner 2
    # have one writer-only key and no auxiliary difference.
    table = np.zeros((6, 4))
    table[:, 1] = [3.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    theta = np.ones((3, 6))
    regime = np.array([0, 1, 2])
    out = audit(owner, writer, np.array([False, False, True]), x, table, theta, regime, x + table[:, 1])
    assert out["writer_before"] == 1.5 and out["writer_after"] == 2.0
    assert out["effects"]["fwd_aux_max"] == pytest.approx(0.5)
    assert out["changed"] == 2
    with pytest.raises(ValueError, match="projection"):
        audit(owner, writer, np.array([False, False, True]), x, table, theta, regime, x)
