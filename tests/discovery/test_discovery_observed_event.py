from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_event as event


def test_run_contract_unwrap_joint_and_fail_closed():
    trial = event.trial("ion_hazard_issue")
    n = len(trial.TRAIN.ARMS)
    z = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    prices = np.concatenate((z, np.zeros((1, 2), np.float32), z), axis=0)
    actual = event.unique(trial, prices)
    np.testing.assert_array_equal(actual, prices[: n + 1])
    prices[-1, 0] += 1
    with pytest.raises(ValueError, match="offset"):
        event.unique(trial, prices)
    with pytest.raises(ValueError):
        event.trial("../file")


def test_products_reuse_both_preceding_supports_and_padding():
    old = np.array([[[0.25, 0.5, 0.75, 1.0, 2.0, 3.0]]], np.float32)
    delta = np.array([[[0.25, 0.0, 4.0]]], np.float32)
    trace = np.array([[0, 4, -1]], np.int16)
    menu = SimpleNamespace(sid=np.array([[1, 4, 6]], np.int32))
    v = SimpleNamespace(
        source=SimpleNamespace(index=np.array([[1, 0, 2]], np.int32)), sid=np.array([-1, 1, 6])
    )
    result, stats = event.splice(old, delta, trace, menu, v)
    np.testing.assert_array_equal(result, [[[0.25, 2.0, 4.0]]])
    assert stats["audited"] == stats["new"] == 1 and stats["reuse"] == 2 and stats["maximum"] == [0.0]
    trace[0, 1] = 9
    with pytest.raises(ValueError):
        event.splice(old, delta, trace, menu, v)


def test_optional_role_and_policy(monkeypatch):
    def adapt(v, *, role, policy):
        return (v, role, policy)

    def fake_apply(run, nets, virtual):
        return run.Table(virtual)

    monkeypatch.setattr(event.physical, "apply", fake_apply)
    run = SimpleNamespace(event_axes=True, Table=adapt)
    assert event.apply(run, None, 9, "history", "full") == (9, "history", "full")


def test_grade_contrasts_separate_complete_vs_additive():
    from scripts.discovery import observed_event_grade as grade

    trial = event.trial("ion_hazard_issue")
    arms = ("paired", *event.arms(trial))
    one = grade.comparisons(trial.PRIMARY[0], arms, event.BASES)
    two = grade.comparisons(trial.PRIMARY[0], arms, ("full", "products"))
    assert len(one) == len(set(one)) == 48 and len(two) == 24 and set(two) < set(one)
    with pytest.raises(ValueError, match="visible"):
        grade.assess("test", {}, {}, "", "environment")
