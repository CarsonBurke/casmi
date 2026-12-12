"""Independent finite-dimensional checks of the public transport envelope."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import linprog

from casmi.eval import transfer, transport
from casmi.eval.transfer import History
from casmi.eval.transport import Envelope, conflicts, held_family


@pytest.mark.parametrize("attack", ["new_release", "duplicate", "unknown", "legacy_fallback"])
def test_archive_condition_registration_cannot_be_guessed(monkeypatch, tmp_path, attack):
    registry = transfer.registered_conditions()
    assert len(registry) == 22
    metrics = {n: {"a": 0.1} for n in registry}
    if attack == "new_release":
        monkeypatch.setitem(transfer.FAMILIES["writer"], "new", 0.5)
    elif attack == "duplicate":
        monkeypatch.setitem(transfer.CONDITIONS, "w1_frame", (*transfer.CONDITIONS["w1_frame"], "v28"))
    elif attack == "unknown":
        monkeypatch.setitem(transfer.CONDITIONS, "guess", ())
    else:
        # Each release name exists, but the modern conditioned rows are absent.
        payload = json.dumps({"system_metrics": metrics}).encode()
        path = tmp_path / transfer.TABLE
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        monkeypatch.setattr(transfer, "TABLE_HASH", hashlib.sha256(payload).hexdigest())
    with pytest.raises(ValueError, match="archive"):
        transfer.history(tmp_path, ("a",))


def test_conditioned_rows_win_over_original_names(monkeypatch, tmp_path):
    metrics = {n: {"a": 0.1} for n in transfer.registered_conditions()}
    metrics.update({f"{n}__v13_cond_f00": {"a": 0.3} for n in transfer.FAMILIES["modern"]})
    payload = json.dumps({"system_metrics": metrics}).encode()
    path = tmp_path / transfer.TABLE
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    monkeypatch.setattr(transfer, "TABLE_HASH", hashlib.sha256(payload).hexdigest())
    h = transfer.history(tmp_path, ("a",))
    np.testing.assert_array_equal(h.x[:, 0], np.where(h.family == "modern", 0.3, 0.1))
    assert h.conditions[-4:] == ("v13_cond_f00",) * 4


def solve_directly(x, y, q, family=None):
    """Independent LP with latent fits, unknown future responses and bounded error."""
    design = np.vstack([x, q])
    m, n = len(q), len(design)
    k = 0 if family is None else max(family) + 2
    eye = np.eye(n + m + k + 1)
    bounds = [(0, 1)] * (n + m) + [(None, None)] * k + [(0, 1)]
    # [latent scores, future measured scores, optional free intercepts, uniform error]
    lhs, rhs = [], []
    for i, row in enumerate(design):
        for j, other in enumerate(design):
            lhs.append(eye[i] - eye[j])
            rhs.append(max(0, max(a - b for a, b in zip(row, other, strict=True))))
        response = 0 if i < len(x) else eye[n + i - len(x)]
        value = y[i] if i < len(x) else 0
        offset = 0 if k == 0 else eye[n + m + (family[i] if i < len(x) else k - 1)]
        for sign in (-1, 1):
            lhs.append(sign * (eye[i] + offset - response) - eye[-1])
            rhs.append(sign * value)

    def minimum(objective):
        result = linprog(objective, A_ub=lhs, b_ub=rhs, bounds=bounds, method="highs")
        assert result.success
        return result.fun

    floor = minimum(eye[-1])
    lhs.append(eye[-1])
    rhs.append(floor)
    vals = eye[n : n + m]
    return (
        floor,
        [minimum(v) for v in vals],
        [-minimum(-v) for v in vals],
        [[-minimum(u - v) for u in vals] for v in vals],
    )


@pytest.mark.parametrize(
    "y",
    [[0, 1, 0.3, 0.45], [0.5, 0.5, 0.5, 0.5], [0.4, 0.5, 0.45, 0.3]],
)
def test_bounds_are_sharp_even_near_zero_and_one(y):
    x = np.array([[0, 1], [0.6, 0.2], [0.6, 0.2], [0.7, 0.5]])
    q = np.array([[0, 0], [1, 1], [0.5, 0.15]])
    fit = Envelope.fit(x, np.array(y))
    f = fit.predict(q)
    floor, low, high, upper = solve_directly(x, y, q)
    assert fit.radius == pytest.approx(floor)
    np.testing.assert_allclose(f.low, low, atol=1e-10)
    np.testing.assert_allclose(f.high, high, atol=1e-10)
    np.testing.assert_allclose(f.upper_delta, upper, atol=1e-10)
    np.testing.assert_allclose(f.worst_regret, np.max(upper, axis=0), atol=1e-10)


def test_pair_bounds_use_joint_constraints_for_nearby_unseen_points():
    fit = Envelope.fit(np.array([[0]]), np.array([0.2]))
    f = fit.predict(np.array([[0.7], [0.71]]))
    assert f.high[1] - f.low[0] > 0.7
    assert f.upper_delta[1, 0] == pytest.approx(0.01)
    assert f.upper_delta[0, 1] == pytest.approx(0)


def test_exclusion_includes_all_models_in_family_for_point_and_selector():
    h = History(
        ("a", "b", "c", "d", "e", "f"),
        np.array(["I", "II", "III", "III", "IV", "IV"]),
        np.array([0.3, 0.4, 0.2, 0.25, 0.1, 0.8]),
        np.array([[0.4], [0.5], [0.3], [0.35], [0.2], [0.9]]),
    )
    changed = replace(h, public=np.array([0.3, 0.4, 0.76, 0.12, 0.98, 0.02]))
    held = ("III", "IV")
    before, after = (held_family(data, held) for data in (h, changed))
    assert before["bounds"] == after["bounds"]
    assert before["minimax"]["chosen"] == after["minimax"]["chosen"] == ["f"]
    assert before["minimax"]["regret"] < after["minimax"]["regret"]
    assert before["pairs"] == 6
    # The three below both training points may tie under a flat extension.
    assert before["forced"] == 3
    assert before["wrong"] == 0 < after["wrong"]
    for group in ("I", "II"):
        assert (
            before["omit_additional_training_family"][group]["chosen"]
            == after["omit_additional_training_family"][group]["chosen"]
        )
    with pytest.raises(ValueError):
        held_family(h, ("unknown",))


def test_monotone_bound_ignores_improvements_on_only_some_coordinates():
    x = np.array([[0.8, 0.8], [0.7, 0.8], [0.9, 0.5]])
    h = History(("a", "b", "c"), np.array(["I", "II", "III"]), np.array([0.2, 0.3, 0.8]), x)
    result = conflicts(h)
    assert result["monotone_error_floor"] == pytest.approx(0.05)
    assert result["nonexpansive_error_floor"] == pytest.approx(0.25)
    assert len(result["reversals"]) == 1
    assert result["reversals"][0]["public_winner"] == "b"


def test_invalid_coordinates_fail():
    with pytest.raises(ValueError):
        Envelope.fit(np.array([[np.nan]]), np.array([0.1]))
    with pytest.raises(ValueError):
        Envelope.fit(np.array([[0.5]]), np.array([1.1]))
    with pytest.raises(ValueError):
        Envelope.fit(np.array([[0.5]]), np.array([0.2])).predict(np.array([[0.1, 0.2]]))


@pytest.mark.parametrize("y", [[0, 1, 0.27, 0.86], [0.1, 0.4, 0.4, 0.7], [0, 0, 0.5, 1]])
def test_family_intercepts_match_independent_lp(y):
    # The third example has no within-family violation. It requires positive
    # slack because the two families disagree on the same pair of inputs.
    x = np.array([[0.1], [0.7], [0.1], [0.7]])
    q = np.array([[0.0], [0.93], [0.5]])
    labels = [0, 0, 1, 1]
    model = transport.FamilyOffsets.fit(x, np.array(y), np.array(labels))
    floor, _, _, upper = solve_directly(x, y, q, family=labels)
    assert model.slack == pytest.approx(2 * floor)
    np.testing.assert_allclose(model.upper_delta(q), upper, atol=1e-10)


def test_paired_screen_uses_named_receipts_and_returns_trial_minus_control(monkeypatch, tmp_path):
    def fixture(root, columns):
        x = np.tile([[0.2], [0.8], [0.2], [0.8]], (1, len(columns)))
        return History(("a", "b", "c", "d"), np.array(["I", "I", "II", "II"]), x[:, 0], x)

    monkeypatch.setattr(transport, "history", fixture)
    scores = {
        name: {"control": 0.2, "trial": 0.8}
        for name in ("v13_C1", "v13_C2", "v13_C2_np", "v13_C2_nonnp", "c3", "exact", "v13cond")
    }
    scores["v13_C2"].update(control_clear=0.6, trial_clear=0.1)
    pair = {"bindings": {"trial": "abc", "control": "xyz"}, "allow_promotion": False, "scores": scores}
    out = transport.paired_stress(tmp_path, pair)
    assert out["c2_delta"]["reversal"] and not out["allow_promotion"]
    assert out["bindings"] == pair["bindings"]
    assert out["panels"].keys() == transport.PANELS.keys()
    for panel in out["panels"].values():
        np.testing.assert_allclose(panel["common_mapping"], [0.6, 0.6])
        np.testing.assert_allclose(panel["shared_family_offset"], [0.6, 0.6])
    del pair["bindings"]["trial"]
    with pytest.raises(ValueError, match="receipts"):
        transport.paired_stress(tmp_path, pair)
