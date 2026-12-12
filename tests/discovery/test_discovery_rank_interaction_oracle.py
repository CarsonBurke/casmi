from types import SimpleNamespace

import numpy as np
import pytest

from casmi import usage
from scripts.discovery import rank_interaction_oracle as audit


def test_differentiate_population_role_and_owner_upper_values():
    views = {
        "v13_C1C2": np.array([1, 1, 0, 0, 0], bool),
        "c3": np.array([0, 0, 1, 1, 1], bool),
        "writer_only": np.array([0, 0, 1, 0, 0], bool),
        "np_shared": np.array([0, 0, 0, 1, 0], bool),
    }
    rr = dict(a=np.array([1.0, 0.0, 0.0, 0.5, 0.0]), b=np.array([0.0, 0.5, 1.0, 0.0, 0.0]))
    hit = np.array([True, True, True, True, False])
    p = audit.privileged(rr, ("a", "b"), views, hit)
    assert p["ceiling"] == pytest.approx(0.95)
    assert p["single"]["exact"] == pytest.approx(0.45)
    assert p["binary"]["exact"] == pytest.approx(0.475)
    assert p["four"]["exact"] == pytest.approx(0.5)
    assert p["owner"]["exact"] == pytest.approx(0.7125)
    assert p["owner"]["gap"] == pytest.approx(0.2375)
    assert p["four"]["choices"]["other_masked"] == "a"
    assert p["unique"]["b"]["n"] == 2
    assert p["unique"]["a"]["exclusive_credit"] == pytest.approx(0.45)
    p2 = audit.privileged({**rr, "c": rr["a"]}, ("a", "b", "c"), views, hit)
    assert p2["unique"]["a"]["n"] == p2["unique"]["c"]["n"] == 0
    rr["a"][-1] = 1
    with pytest.raises(ValueError, match="outside retained"):
        audit.privileged(rr, ("a", "b"), views, hit)


def test_archived_projection_uses_name_order_and_fallback():
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    d = SimpleNamespace(
        owner=np.array([0, 0, 1, 1]),
        start=np.array([0, 2]),
        fallback=np.array([np.nan, np.nan, -1.0, -2.0]),
        x={"a": x},
        names={"a": ("bar", "foo")},
    )
    axis = np.array([0, 1])
    active = np.ones(2, bool)
    tables = {str(n): dict(test=1, params={"a": dict(slopes=dict(foo=2.0, bar=1.0))}) for n in axis}
    np.testing.assert_array_equal(audit.reconstruct(d, axis, active, tables)["a"], [5.0, 11.0, -1.0, -2.0])
    del tables["0"]["params"]["a"]["slopes"]["bar"]
    with pytest.raises(ValueError, match="wrong coefficients"):
        audit.reconstruct(d, axis, active, tables)
    print(usage.process())


def test_order_digest_checked_before_maximizing():
    old = {"splits": {"libraries": {"orders": {"k": "old"}}}}
    with pytest.raises(ValueError, match="order drift"):
        audit.read("libraries", {}, None, {}, {"k": "new"}, old)
