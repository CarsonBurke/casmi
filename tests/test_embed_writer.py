"""`casmi.inverse.embed.RowWriter`: items land in their rows, commits follow the writes, a failure stops later
writes and commits (a resume must never skip an unwritten item)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.inverse.embed import Pending, RowWriter


class Failing(Pending):
    def numpy(self) -> np.ndarray:
        raise OSError("device copy failed")


def target(tmp_path, rows: int, d: int):
    path = tmp_path / "emb.npy"
    emb = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(rows, d))
    header = emb.offset
    del emb
    return path, header


def test_items_land_in_their_rows_and_commits_follow_writes(tmp_path):
    rows, d = 10, 4
    path, header = target(tmp_path, rows, d)
    want = np.arange(rows * d, dtype=np.float16).reshape(rows, d)
    committed = []

    def commit(at):
        committed.append((at, np.load(path)[:at].copy()))

    with RowWriter(path, header, d * 2) as w:
        for a in (6, 0, 3, 8):  # out of order on purpose: rows come from `row`, not submission order
            b = {6: 8, 0: 3, 3: 6, 8: 10}[a]
            w.put(a, Pending(torch.from_numpy(want[a:b].copy()), None), (lambda b=b: commit(b)) if a == 3 else None)
    assert np.array_equal(np.load(path), want)
    (at, seen), = committed
    assert at == 6 and np.array_equal(seen[:6], want[:6])  # rows 0..5 were on disk when the commit ran


def test_a_failed_write_stops_later_commits(tmp_path):
    rows, d = 6, 2
    path, header = target(tmp_path, rows, d)
    committed = []
    with pytest.raises(OSError, match="device copy failed"), RowWriter(path, header, d * 2) as w:
        w.put(0, Pending(torch.ones(2, d, dtype=torch.float16), None))
        w.put(2, Failing(torch.ones(2, d, dtype=torch.float16), None))
        w.put(4, Pending(torch.ones(2, d, dtype=torch.float16), None), lambda: committed.append(6))
    assert committed == []
    assert not np.load(path)[4:].any()  # nothing written after the failure
