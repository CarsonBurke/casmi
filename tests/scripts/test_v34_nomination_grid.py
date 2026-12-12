"""Protect training-role boundaries, local ordinal order and pre-existing channels."""

import numpy as np
import polars as pl
import pytest

from scripts.v34 import nomination_grid as grid


def fixture(graph_first=True):
    # Alternating full archive roles, non-monotone scanner and molecule IDs.
    frame = pl.DataFrame({"cell": [9, 1, 9]})
    ids = np.array([100, 105, 8, 7, 110, 106])
    rows = np.array([102, 100, 40, 39, 101, 3])
    original = np.array([0, 1, 4, 5, 6, 7])
    off = np.r_[0, np.cumsum([3, 0, 1, 2, 2, 3, 1, 2])]
    d = grid.plan(frame, ids, rows, original, off)
    old = {"global": np.arange(64, dtype=np.float32).reshape(8, 2, 4)}
    old["obs"] = np.arange(off[-1] * 32, dtype=np.float32).reshape(-1, 2, 16)
    old["obs"][off[2] : off[4]] = np.nan
    old["global"][2:4] = np.nan
    pos, order = grid.additional(d, graph_first=graph_first)
    g = np.zeros((len(pos), 4), np.float32)
    g[:, 0] = order["scan_ids"]
    g[:, 1] = order["rows"]
    obs = np.zeros((order["off"][-1], 16), np.float32)
    obs[:, 0] = np.arange(len(obs)) - np.repeat(order["off"][:-1], np.diff(order["off"]))
    obs[:, 4] = 1.0
    obs[:, -2:] = np.repeat(g[:, 1::-1], np.diff(order["off"]), axis=0)
    return d, old, {"obs": obs, "global": g, "position": pos}


@pytest.mark.parametrize("graph_first", [False, True])
def test_all_cells_preserve_ordinal_and_use_only_permitted_archive_slots(graph_first):
    d, old, extra = fixture(graph_first)
    assert len(extra["position"]) == 8
    result = grid.assemble(d, old, extra)
    assert set(result) == {"start", "candidate", "ion_off", "obs", "global"}
    np.testing.assert_array_equal(result["start"], [0, 4, 8, 10, 12, 16, 20])
    for i, original in enumerate(d["original"]):
        start, end = result["start"][i : i + 2]
        a, b = d["off"][original : original + 2]
        for j in range(start, end):
            k = result["candidate"][j]
            x, y = result["ion_off"][j : j + 2]
            block = result["obs"][x:y]
            assert len(block) == b - a
            if i // 2 == k // 2:
                np.testing.assert_array_equal(result["global"][j], old["global"][original, k % 2])
                np.testing.assert_array_equal(block, old["obs"][a:b, k % 2])
            else:
                np.testing.assert_array_equal(result["global"][j, :2], [d["scans"][i], d["rows"][k]])
                np.testing.assert_array_equal(block[:, 0], np.arange(b - a))
    assert np.isfinite(result["obs"]).all() and np.isfinite(result["global"]).all()


@pytest.mark.parametrize("bad", ["repeat", "measured", "truncated", "missing", "nonfinite"])
def test_rejects_inconsistent_incremental_arrays(bad):
    d, _, extra = fixture()
    if bad == "repeat":
        extra["position"][0] = extra["position"][1]
    elif bad == "truncated":
        extra["obs"] = extra["obs"][:-1]
    elif bad == "measured":
        extra["obs"][0, -2] += 1
    elif bad == "missing":
        extra["obs"][0, 6] = 1
    else:
        extra["global"][0, 3] = np.nan
    with pytest.raises(ValueError):
        grid.verify_increment(d, extra)


def test_refuses_wrong_archive_orientation_and_interleaved_assignment(monkeypatch):
    d, _, _ = fixture()
    p = pl.DataFrame({"cell": [1, 2, 1]})
    with pytest.raises(ValueError, match="paired scan"):
        grid.plan(p, d["scans"], d["rows"], d["original"][::-1], d["off"])
    ix = d["candidate"].copy()
    ix[0] = ix[1]
    monkeypatch.setattr(grid.nomination, "nomination_grid", lambda _: (d["start"], ix))
    with pytest.raises(ValueError, match="assignment"):
        grid.plan(p, d["scans"], d["rows"], d["original"], d["off"])
