"""The same query must have the same evidence at every shared raw address."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import duplex_regate as gate
from scripts.discovery import duplex_regate_prices as issue


def menu(positions, native):
    p = np.array(positions, np.int64)
    valid = p >= 0
    t = np.array(native, np.float32)
    return gate.gate.menu(
        dict(
            positions=p,
            sid=p.astype(np.int32),
            groups=np.where(valid, p // 2, -1).astype(np.int32),
            native=t,
            scores=t.astype(float) * gate.BETA + np.maximum(0, p),
        )
    )


def test_fixed_reconstruction_with_changed_prefix():
    old = menu([[0, 1, -1], [3, 2, 4]], [[4, 5, 0], [3, 1, 1]])
    new = menu([[1, 0, -1], [4, 5, 2]], [[8, 6, 0], [4, 1, 2]])
    raw = np.array([6, 8, 2, 3, 4, 1], np.float32)
    edits, stats = gate.project(old, new, raw)
    assert stats["common"] == 4 and stats["new"] == 1
    assert edits["overlap"].tolist() == [[1, 0, -1], [2, -1, 1]]
    assert edits["fixed"].tolist() == [[6, 8, 0], [3, 2, 4]]
    new.scores[1, 2] += 1e-5
    with pytest.raises(ValueError, match="unrestricted"):
        gate.project(old, new, raw)


def test_paired_sentinel_and_padding():
    old = menu([[0, 1, -1]], [[1, 3, 0]])
    new = menu([[1, 0, -1]], [[3, 1, 0]])
    edits, _ = gate.project(old, new, np.array([1, 3], np.float32))
    db = SimpleNamespace(**vars(old), absolute=np.array([[2, 5, 0]], np.float32), base=old.scores)
    params = [0.5, 0.38, 0]
    db.prices = issue.price(db.groups, db.native.astype(float) * gate.BETA, db.base, db.absolute, params)
    x = SimpleNamespace(**edits, density=np.zeros_like(db.base))
    out, audit = issue.controls(db, new, x, np.array([[5, 3, 0]], np.float32), params)
    np.testing.assert_allclose(out["cached"], db.prices[:, [1, 0, 2]])
    np.testing.assert_array_equal(out["prices"], out["no_d"])
    np.testing.assert_array_equal(out["fixed"], db.prices)
    assert audit["changed"] == 1 and audit["common"] == 2
    assert all(not a[:, -1].any() for a in out.values())
