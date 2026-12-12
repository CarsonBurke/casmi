"""Synthetic packed rosters and graph-major joins without a Forward checkpoint."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi.v34 import serving
from scripts.v34 import raw_reader
from scripts.v34.slate_model import aggregate


class Store:
    status = np.array([0, 1, 0])

    def __len__(self):
        return len(self.status)


def test_restore_cannot_hide_missing_graph_by_wrapping_request_keys():
    # Both requested keys become 0 in uint8. Only the first graph came back.
    grid = SimpleNamespace(rows=np.array([0]), scan_ids=np.array([0]))
    with pytest.raises(ValueError, match="grid"):
        raw_reader._restore(grid, np.array([0, 0], "u1"), np.array([0, 64], "u1"), 4)


def test_restore_widens_valid_keys_and_rejects_request_aliases():
    grid = SimpleNamespace(rows=np.array([0, 64]), scan_ids=np.array([0, 0]))
    ids = np.zeros(3, dtype=np.uint8)
    rows = np.array([64, 0, 64], dtype=np.uint8)
    np.testing.assert_array_equal(raw_reader._restore(grid, ids, rows, 4), [1, 0, 1])
    # (63, 4) aliases (64, 0) if the request scan axis goes unchecked.
    with pytest.raises(ValueError):
        raw_reader._restore(grid, np.array([0, 4]), np.array([0, 63]), 4)


@pytest.mark.parametrize("values", [(1, np.bool_(True)), [1, 0.0], np.array([], dtype=float)])
def test_indices_reject_noninteger_inputs_even_when_castable(values):
    with pytest.raises(ValueError):
        raw_reader._indices(values, 2)


def test_empty_python_group_represents_an_owner_without_usable_scans():
    reader = raw_reader.RawReader.__new__(raw_reader.RawReader)
    out = reader.score_packed(Store(), SimpleNamespace(kept=np.zeros(0, bool)), [[], []], [1, 0, 1], [0, 2, 1])
    np.testing.assert_array_equal(out["n_scans"], [0, 0, 0])
    for name in serving.SCORES:
        assert np.isnan(out[name]).all()


@pytest.mark.parametrize(
    "groups, owners, rows",
    [
        ([[1, False], [2]], [1, 0], [1, 0]),
        ([[1], [0]], [1, False], [1, 0]),
        ([[1], [0]], [1, 0], [1, False]),
    ],
    ids=["scans", "owners", "rows"],
)
def test_boolean_padding_must_not_become_a_real_index(groups, owners, rows):
    with pytest.raises(ValueError):
        _, schedule = serving.plan(Store(), SimpleNamespace(kept=np.ones(3, bool)), groups, owners, rows)
        list(schedule)


@pytest.mark.parametrize("limit", [1, 4, 5, 6, 10])
def test_soft_limit_preserves_slot_votes_and_empty_neighbors(limit):
    # Empty owners surround an exact-cost four-vote owner and a six-vote
    # owner. The latter repeats a drawing. Their scan orders are nonmonotone.
    groups = [np.array(g, dtype=np.int64) for g in ([], [5, 1], [], [4, 0, 3], [], [2], [])]
    owners = np.array([3, 0, 5, 1, 4, 3, 1, 6, 2])
    rows = np.array([2, 1, 2, 0, 2, 2, 2, 0, 1])
    seen = np.zeros(len(rows), dtype=int)
    result = np.full(len(rows), -1.0)
    for block in raw_reader._blocks(groups, owners, rows, limit):
        np.add.at(seen, block.slots, 1)
        assigned = owners[block.slots]
        live = {o for o in assigned if len(groups[o])}
        for owner in live:
            np.testing.assert_array_equal(block.slots[assigned == owner], np.flatnonzero(owners == owner))
        if len(block.ids) > limit:
            assert len(live) == 1
        if not len(block.ids):
            result[block.slots] = np.nan
            continue
        keys = sorted(set(zip(block.rows, block.ids, strict=True)))
        graphs, scans = np.asarray(keys).T
        grid = SimpleNamespace(rows=graphs, scan_ids=scans)
        pos = serving.restore(grid, block.ids, block.rows, 6)
        result[block.slots] = aggregate(10.0 * graphs + scans, block.off, pos)
    np.testing.assert_array_equal(seen, np.ones(len(rows)))
    expected = [10 * r + groups[o].mean() if len(groups[o]) else np.nan for o, r in zip(owners, rows, strict=True)]
    np.testing.assert_array_equal(result, expected)
