"""Source shift checks without any external data."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_transfer_source_shift as source


def fixture():
    ids = np.array([[4, 3, -1], [6, 3, -1], [4, -1, -1], [-1, -1, -1]])
    menu = SimpleNamespace(
        sid=ids,
        groups=ids // 2,
        scores=np.array([[3.0, 2.5, 0.0], [2.0, 1.0, 0.0], [9.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    price = np.array([[[-2.0, -1.0, 0.0], [9.0, 9.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    scores = SimpleNamespace(arms=("joint",), preserve=price, cross=price)
    public = np.zeros((3, 12), np.float32)
    public[1] = 1
    return menu, scores, dict(physical=np.array([3, 4, 6]), public=public)


def test_changed_leader_validity_rank_ties_edges_and_empty_owners():
    result = source.describe(*fixture(), np.ones(4, bool), np.ones(12))
    assert result["active"] == 3 and result["owners"] == 4 and result["singleton"] == 1
    assert result["bins"] == [0, 1, 1, 0, 0, 1]
    assert result["median_gap"] == 0.75
    assert result["leader"]["in_coconut"]["positive"] == 2
    assert result["nonleader"]["total"] == 2
    assert result["preserve"]["changed"] == result["cross"]["inventory"] == 1
    assert result["cross"]["leader"]["pc_literature"]["positive"] == 1
    assert result["cross"]["public"] == -12
    assert result["cross"]["synonym"] == -1
    assert result["cross"]["flips"] == [0, 1, 0, 0, 0, 0]


def test_identity_and_source_masks_cannot_be_interchanged():
    menu, scores, arrays = fixture()
    with pytest.raises(ValueError, match="invalid assignment"):
        source.describe(menu, scores, arrays, np.ones(3, bool), np.ones(12))
    arrays["physical"][1] += 1
    with pytest.raises(ValueError, match="physical"):
        source.describe(menu, scores, arrays, np.ones(4, bool), np.ones(12))


def rows(n, flips):
    return {"bins": n, "preserve": {"flips": flips}, "cross": {"flips": flips}}


def test_standardization_uses_identical_support_and_weights_without_smoothing():
    sample = rows([8, 2, 0], [4, 2, 0])
    visible = rows([2, 2, 6], [2, 0, 6])
    got = source.standardized(sample, visible)
    assert got["support"] == 4 and got["excluded"] == 6
    assert got["effective"] == pytest.approx(16 / 2.5)
    assert got["preserve"]["expected"] == 0.75
    assert got["preserve"]["observed"] == 0.5
    assert got["cross"]["source"] == 0.6
    assert got["cross"]["difference"] == 0.25
    with pytest.raises(ValueError, match="support"):
        source.standardized(sample, rows([0, 0, 4], [0, 0, 2]))
    with pytest.raises(ValueError, match="more changes"):
        source.standardized(sample, rows([1, 1, 0], [2, 0, 0]))


def test_load_binds_all_scores_before_roster_access(monkeypatch):
    def fail(pin):
        assert pin == source.shift.PIN
        raise ValueError("no closure")

    monkeypatch.setattr(source.issue, "load", fail)
    monkeypatch.setattr(source.inputs, "load", lambda *args: pytest.fail("access before closure"))
    with pytest.raises(ValueError, match="no closure"):
        source.read()
