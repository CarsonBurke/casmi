"""Owner isolation and exact preservation of the v13 tail."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import atom_council_grade as grade
from scripts.discovery import atom_council_issue as issue


def test_owner_alignment():
    live = np.array([[True, False, True], [False, False, False], [True, True, False]])
    idx = np.array([[2, 0], [-1, -1], [6, 7]], np.int64)
    issue.validate_positions(live, idx)
    for item in (-2, 0, 6, 8, 12):
        wrong = idx.copy()
        wrong[2, 1] = item
        with pytest.raises((RuntimeError, ValueError, AssertionError)):
            issue.validate_positions(live, wrong)


def test_prefix_reorders_only_its_positions(monkeypatch):
    n, d = 4, 28
    positions = np.arange(n * d).reshape(n, d)[:, :15].copy()
    truth = np.array([0, 1, 15, 24])
    hit = truth[:, None] == np.arange(d)
    menu = SimpleNamespace(groups=np.zeros((n, d), int), valid=np.ones((n, d), bool))
    z = -np.broadcast_to(np.arange(d, dtype=float), (n, d))
    ref = SimpleNamespace(
        scores=z, hit=hit, tie=-z, family=np.arange(n), cells={}, expected=(1 + 0.5 + 1 / 16 + 1 / 25) / 4
    )
    monkeypatch.setattr(issue, "prefix", lambda menu: positions)
    monkeypatch.setattr(
        grade.common,
        "intervals",
        lambda role, fam, cells, values, pairs: ({k: v.mean() for k, v in values.items()}, {}),
    )
    logits = np.zeros((6, n, 15), float)
    logits[:, :, 1] = 10.0
    report = grade.leading(menu, ref, logits, positions, z)
    assert report["changes"]["leading"] == dict(spoil=1, rescued=1)
    assert report["points"]["leading"] == ref.expected and report["n"] == 2
    assert report["changes"]["native"] == dict(spoil=0, rescued=0)
