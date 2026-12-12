"""Tests for append-only grading across hypothesis changes."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from casmi.eval import cumulative as c


def sample():
    n = 60
    ids = [f"q{i}" for i in range(n)]
    member = np.arange(n) % 2 == 0
    return ids, member, c.Design.build(ids, np.arange(n) // 2, member, draws=520)


def test_sequential_equals_joined_adjustment_and_reversing_is_free():
    _, _, design = sample()
    x, y = np.random.default_rng(8).uniform(-1, 1, (2, 60))
    records, joint = design.measure({"x": x, "reverse": -x, "y": y, "tied": x * 0})
    old, first = design.measure({"x": x})
    _, second = design.measure({"y": y})
    assert records["x"] == old["x"]
    np.testing.assert_allclose(np.maximum(first, second), joint, atol=1e-12)
    assert c.intervals(records, 3.5)["tied"]["simultaneous95"] == [0, 0]
    assert records["reverse"]["se"] == records["x"]["se"]
    assert records["reverse"]["delta"] == -records["x"]["delta"]


def test_new_control_reread_and_roster_change(tmp_path, monkeypatch):
    ids, member, design = sample()
    root = tmp_path / c.ROOT
    root.mkdir(parents=True)
    blank = np.zeros(design.draws)
    c.initialize(root / "history.sqlite", blank)
    monkeypatch.setattr(c, "load_design", lambda _: (design, {}, blank))
    x = np.random.default_rng(7).uniform(-1, 1, len(member))

    def issue(base, trial, dx):
        return c.record(tmp_path, ids, member, "raw/weights", base, trial, {"rr": dx})

    first = issue("previous", "new", x)
    assert first == issue("previous", "new", x)
    with pytest.raises(ValueError, match="graded differently"):
        issue("previous", "new", -x)
    current = issue("other", "new", x[::-1])
    assert current["critical95"] >= first["critical95"]
    assert current["comparisons"] == 2
    assert issue("previous", "new", x)["as_of"] == current["as_of"]
    with pytest.raises(ValueError, match="owner order"):
        c.record(tmp_path, ids[::-1], member, "raw/weights", "a", "b", {"rr": x})
    assert c.history(tmp_path)["as_of"] == current["as_of"]
    with sqlite3.connect(root / "history.sqlite") as db:
        db.execute("DELETE FROM grades WHERE rowid=1")
    with pytest.raises(ValueError, match="changed screen history"):
        c.history(tmp_path)


def test_concurrent_compare_and_append(tmp_path):
    path = tmp_path / "history.sqlite"
    initial = np.zeros(6)
    c.initialize(path, initial)

    def insert(index):
        return c._journal(path, initial, key=str(index), body={"i": index}, maxima=initial + index)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(insert, [1, 7, 5, 1, 5, 3]))
    records, critical, _ = c._journal(path, initial)
    assert set(records) == {"1", "3", "5", "7"} and critical == 7
    with pytest.raises(FileExistsError):
        c.initialize(path, initial)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -1.1])
def test_invalid_deltas(invalid):
    _, _, d = sample()
    with pytest.raises(ValueError, match="invalid paired"):
        d.measure({"x": np.full(60, invalid)})


def test_draw_binding():
    from dataclasses import replace

    _, _, d = sample()
    with pytest.raises(ValueError, match="changed family draw"):
        replace(d, draw_sha="wrong").measure({"a": np.zeros(60)})
