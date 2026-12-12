"""A neutral observation belongs to one oriented mass class and one spectrum."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import path_ladder_issue as issue
from scripts.discovery import path_ladder_table as tables


def _fixture():
    b = SimpleNamespace(
        sid=np.array([-1, 55], np.int32),
        index=np.array([[1, 0]], np.int32),
        whole=np.zeros((2, 24), np.uint8),
        cut_off=np.array([0, 0, 2], np.int32),
        cuts=np.zeros((2, 24), np.uint8),
        sites=np.zeros((2, 48, 8), np.uint8),
        values=np.ones((1, 96, 16), np.float32),
    )
    b.whole[1, 8:10] = [15, 22]
    b.cuts[:, 4] = 1
    b.cuts[:, 1] = 1
    b.cuts[:, 8] = [4, 11]
    b.cuts[:, 9] = [10, 12]
    b.sites[1, 0, 0] = 8
    b.sites[1, 1, 0] = 6
    sig = np.zeros((2, 56), np.uint8)
    sig[:, 4:24] = b.cuts[:, 4:24]
    sig[:, 29:48] = b.whole[1, 5:24]
    sig[:, 48:] = b.sites[1, :2, :4].flatten()
    x = dict(
        entry=np.array([[1, 0, 1, 9, -2]], np.int32),
        code=np.array([0, 1], np.int32),
        cut_off=np.array([0, 2], np.int32),
        mass=np.array([3, 2], np.int32),
        signature=sig,
        moments=np.arange(128, dtype=np.uint8).reshape(2, 2, 32),
    )
    return b, x


def test_full_orientation_and_negative_mass_shift(tmp_path):
    b, x = _fixture()
    v = issue.View(b, "full", np.array([[9, -1]]), b.sites)
    ions = np.concatenate([np.zeros_like(b.values), b.values])
    v.read(x, 0, ions)
    assert v.done.all() and v.alias.tolist() == [1, 0]
    with pytest.raises(ValueError, match="duplicate"):
        v.read(x, 0, ions)
    issue._write(tmp_path, "history", [v], [x["moments"]], {})
    np.testing.assert_array_equal(
        np.fromfile(tmp_path / "history" / "moments", np.uint8), x["moments"].ravel()
    )


def test_detect_changed_carrier_and_side():
    b, x = _fixture()
    v = issue.View(b, "full", np.array([[9, -1]]), b.sites)
    ions = np.repeat(b.values, 2, 0)
    ions[1, 0, 6] += 1
    with pytest.raises(ValueError, match="changed raw profile"):
        v.read(x, 0, ions)
    x["signature"][0, 9] += 1
    with pytest.raises(ValueError, match="ordered cut"):
        issue.View(b, "full", np.array([[9, -1]]), b.sites).read(x, 0, np.repeat(b.values, 2, 0))


def test_historical_lookup_only_shares_identical_ordered_inventory():
    b, x = _fixture()
    _, sig = issue.trajectory_ladder_marks.fit_groups(b, 0)
    sig = np.concatenate([sig, sig[:1], sig[:1], sig[:1], sig[:1], sig[:1]])
    sig[2, 4] = 2
    sig[3, 9] += 1
    sig[4, 40] += 1
    sig[5, 16] += 1
    key = sig.view(np.uint64)
    owners = np.array([0, 0, 0, 0, 0, 0, 1], np.int32)
    book = issue._book(owners, key, 16)
    found = np.full(len(key), -1, np.int32)
    issue._recover(
        x["entry"],
        x["cut_off"],
        x["code"],
        x["signature"].view(np.uint64),
        x["mass"],
        2,
        7,
        np.array([-1, 0], np.int32),
        owners,
        key,
        *book,
        found,
    )
    assert found.tolist() == [8, 7, -1, -1, -1, -1, -1]


def test_repeat_owner_and_masked_rows():
    _, x = _fixture()
    store = SimpleNamespace(
        width=2, c_off=torch.tensor([0, 0, 0, 2, 2], dtype=torch.int32), cost=np.array([[0, 0], [2, 0]])
    )
    ladder = tables.Ladder(store, torch.tensor([1, 0], dtype=torch.int32), torch.from_numpy(x["moments"]))
    b = SimpleNamespace(
        cut=torch.zeros((5, 24), dtype=torch.uint8),
        candidate=torch.tensor([0, 0, 4, 4, 0], dtype=torch.int32),
        cut_live=torch.tensor([1, 1, 1, 1, 0], dtype=torch.bool),
    )
    out = ladder(torch.tensor([1, 0, 1], dtype=torch.int32), b)
    assert torch.equal(out[:4], ladder.moments[[1, 0, 1, 0]]) and not out[4].any()
    with pytest.raises(ValueError, match="owner indices"):
        ladder(torch.tensor([1, 0, 1]), b)
