from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_regate_context as context


def test_compact_selection_across_shards():
    a = np.arange(6 * 64, dtype=np.uint8).reshape(6, 2, 32)
    labels = np.array([2, 0, 4, 4, 1, 1, 2], dtype=np.int32)
    alias, m = context.compact(labels, [a[:2], a[2:4], a[4:]])
    assert alias.dtype == np.int32 and m.dtype == np.uint8
    np.testing.assert_array_equal(m, a[[0, 1, 2, 4]])
    np.testing.assert_array_equal(m[alias], a[labels])
    with pytest.raises(ValueError):
        context.compact(np.array([-1]), [a])
    with pytest.raises(ValueError):
        context.compact(np.array([6]), [a])


def test_exact_source_addresses(monkeypatch):
    monkeypatch.setattr(context.support, "SIZES", dict(history=1, prospective=1))
    menus, positions = {}, {}
    for i, role in enumerate(context.ROLES):
        m = SimpleNamespace(
            valid=np.array([[True, True]]),
            sid=np.array([[17, 28]]),
            positions=np.array([[6, 10]], dtype=np.int32),
        )
        menus[role] = {k: ({"full": m, "products": m},) for k in context.ALL}
        positions[role] = {
            k: {p: np.array([[-2, 1 + 2 * i]]) for p in context.POLICIES} for k in context.ARMS
        }
    args = (
        menus,
        np.arange(2),
        np.arange(4).reshape(2, 2),
        positions,
        np.array([0, 2]),
        np.array([[17, 28], [17, 28]]),
    )
    expected = np.array([[6, 10], [6, 10]], np.int32)
    expected[1] += context.raw.source.ROLES["history"]
    np.testing.assert_array_equal(context.positions(*args), expected)
    with pytest.raises(ValueError):
        context.positions(*args[:-1], np.array([[17, 28], [17, 29]]))
    positions["history"]["balanced"]["products"][0, 1] = 3
    with pytest.raises(ValueError):
        context.positions(*args)


def test_signed_payload_round_trip(tmp_path):
    path = tmp_path / "stage"
    data = dict(moments=np.arange(100, dtype=np.uint8))
    context.publish(path, {"schema": "test"}, data)
    pin = context.digest(path / "receipt.json")
    doc = context.receipt(path, pin)
    assert doc["binding"]["schema"] == "test"
    np.testing.assert_array_equal(context.packet(path, doc)["moments"], data["moments"])
    with pytest.raises(ValueError):
        context.packet(path, {**doc, "sha": "0" * 64})
    with pytest.raises(ValueError):
        context.publish(path, {}, data)
