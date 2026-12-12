from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_issue_audit as audit


def test_cutoff_independent_raw_score_and_boundary_order():
    raw = np.array([1.0, 2.0, 1.0, -3.0, -4.0])
    menu = np.array([[21, 20], [33, 34]])
    z = np.array([[2.0, 1.0], [-3.0, -4.0]])
    axis = SimpleNamespace(scores=np.array([0, 3, 5]))
    start = np.array([20, 33])
    audit.boundary(menu, z, raw, axis, start)
    with pytest.raises(ValueError, match="higher-priority"):
        audit.boundary(np.array([[21, 22], [33, 34]]), z, raw, axis, start)
    with pytest.raises(ValueError, match="score moved"):
        audit.boundary(menu, z + 1, raw, axis, start)


def test_validate_identity_and_exception_ledger(monkeypatch):
    monkeypatch.setattr(audit, "EXCEPTIONS", ((3, 5),))
    ids = np.arange(8)
    menu = np.array([[3, 2], [5, -1]])
    audit.identities(menu, ids)
    with pytest.raises(ValueError, match="duplicate"):
        audit.identities(np.array([[3, 5]]), ids)
    ids[5] = 2
    with pytest.raises(ValueError, match="nonrepresentative"):
        audit.identities(menu, ids)


def test_temperature_identifies_known_binary_condition_and_ignores_miss():
    # An exact 3:1 winner rate. Padding and an unreached answer carry no conditional likelihood.
    z = np.tile([1.0, 0.0, 99.0], (5, 1))
    live = np.tile([True, True, False], (5, 1))
    result = audit.conditional(z, live, np.array([0, 0, 0, 1, 3]))
    assert result["beta"] == pytest.approx(np.log(3))
    assert result["best"]["confidence"] == pytest.approx(0.75)


def test_standardization_uses_query_weights_and_rejects_unmatched():
    a = (None, np.array([0, 1, 1]), np.array([1.0, 0.0, 0.0]))
    b = (None, np.array([0, 0, 1]), np.array([1.0, 1.0, 0.0]))
    assert audit.standardized(a, b)["remaining"] == 0.0
    with pytest.raises(ValueError):
        audit.standardized(a, (None, np.array([2]), np.array([0.0])))
