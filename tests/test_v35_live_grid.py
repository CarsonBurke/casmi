"""Synthetic equivalence between the live graph order and an independent scan ledger."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.v34.physical_grid import PhysicalGrid
from casmi.v34.serving import blocks
from casmi.v35.choice import ARMS
from casmi.v35.grid import means, project


def _fixture(groups=([9, 2, 5], [], [8, 1]), lengths=(0, 1, 0, 3, 3, 48, 1, 1, 7, 3)):
    # Interleaved owners, sparse acquisition IDs and two spellings of row 7.
    owners = np.array([2, 0, 1, 0, 2, 0, 2])
    rows = np.array([9, 7, 3, 1, 1, 7, 0])
    (block,) = blocks([np.array(g, dtype=np.int64) for g in groups], owners, rows)
    keys = sorted(set(zip(block.rows, block.ids, strict=True)))
    graphs, scans = np.array(keys).T
    sizes = np.array(lengths)[scans]
    off = np.r_[0, sizes.cumsum()]
    g = np.arange(len(keys) * 4, dtype="f").reshape(-1, 4)
    obs = np.arange(off[-1] * 16, dtype="f").reshape(-1, 16)
    obs[:, 6] = obs[:, 4] == 0
    obs[:, 14:] = np.repeat(g[:, 1::-1], sizes, axis=0)
    grid = PhysicalGrid(scans, graphs, off, torch.from_numpy(obs), torch.from_numpy(g))
    return block, grid


@pytest.mark.parametrize("empty", [False, True])
def test_project_reorders_ions_exactly_and_restores_repeated_votes(empty):
    block, grid = _fixture(**({"lengths": (0,) * 10} if empty else {}))
    data, order = project(block, grid, 10)
    assert set(data) == {"start", "ion_off", "obs", "global"}
    assert all(x.flags.c_contiguous for x in data.values())
    # Reconstruct each requested vote by key, including its original peak order.
    source = dict(zip(zip(grid.scan_ids, grid.rows, strict=True), range(len(grid.rows)), strict=True))
    keys = sorted(source)
    sizes = [sum(key[0] == i for key in keys) for i in sorted(set(block.ids))]
    np.testing.assert_array_equal(data["start"], np.r_[0, np.cumsum(sizes)])
    assert data["ion_off"][0] == 0 and data["ion_off"][-1] == len(grid.obs)
    assert len(keys) < len(order)
    for k, key in enumerate(keys):
        i = source[key]
        a, b = data["ion_off"][k : k + 2]
        np.testing.assert_array_equal(data["obs"][a:b], grid.obs[grid.off[i] : grid.off[i + 1]].numpy())
        np.testing.assert_array_equal(data["global"][k], grid.global_scores[i].numpy())
    assert [keys[i] for i in order] == list(zip(block.ids, block.rows, strict=True))
    # Cancellation distinguishes caller scan order from ascending scan order.
    values = np.array([{9: 1e17, 2: -1e17, 5: 1.0}.get(i, i + r) for i, r in keys])
    scores = {arm: values * (k + 1) for k, arm in enumerate(ARMS)}
    result = means(scores, block.off, order)
    for arm in ARMS:
        for i, (a, b) in enumerate(zip(block.off[:-1], block.off[1:], strict=True)):
            if a == b:
                assert np.isnan(result[arm][i])
            else:
                wanted = [scores[arm][keys.index((block.ids[j], block.rows[j]))] for j in range(a, b)]
                assert result[arm][i] == np.add.reduceat(wanted, [0])[0] / len(wanted)


def test_identity_layout_keeps_numpy_views_and_averages_duplicate_drawings():
    block, grid = _fixture(([5], [], []))
    plain = SimpleNamespace(
        scan_ids=grid.scan_ids,
        rows=grid.rows,
        off=grid.off,
        obs=grid.obs.numpy(),
        global_scores=grid.global_scores.numpy(),
    )
    data, order = project(block, plain, 10)
    assert np.shares_memory(data["obs"], plain.obs)
    assert np.shares_memory(data["global"], plain.global_scores)
    scores = dict.fromkeys(ARMS, np.array([1.0, 7.0]))
    result = means(scores, block.off, order)
    np.testing.assert_array_equal(result["full"], [7, 1, 7, np.nan, np.nan, np.nan, np.nan])


def test_invalid_grid_and_alignment_rejected_before_issue():
    block, grid = _fixture()
    with pytest.raises(ValueError, match="grid"):
        project(block._replace(rows=block.rows + 1), grid, 10)
    altered = SimpleNamespace(**vars(grid))
    altered.off = grid.off.copy()
    altered.off[1] -= 1
    with pytest.raises(ValueError, match="inconsistent ion counts"):
        project(block, altered, 10)
    altered.off = grid.off
    altered.global_scores = grid.global_scores.double()
    with pytest.raises(ValueError, match="evidence"):
        project(block, altered, 10)


def test_means_rejects_dropped_rows_invalid_votes_and_missing_arms():
    scores = dict.fromkeys(ARMS, np.arange(3, dtype=float))
    off = np.array([0, 3])
    for order in ([0, -1, 1], [0, 0, 2], [0, 0, 1], [0, 1, 3], [0, 1]):
        with pytest.raises(ValueError):
            means(scores, off, np.array(order))
    for broken in ({"full": scores["full"]}, dict(scores, context=np.array([1, 2, np.nan]))):
        with pytest.raises(ValueError):
            means(broken, off, np.arange(3))
    with pytest.raises(ValueError):
        means(scores, np.array([0, 2, 1, 3]), np.arange(3))
