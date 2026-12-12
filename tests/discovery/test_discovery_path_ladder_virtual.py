from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import path_ladder_virtual_issue as project
from scripts.discovery import trajectory_ladder_marks as marks


def _inputs():
    # A physically repeated first molecule, an asymmetric bond, another with
    # higher order, one altered parent and a distinct high-word inventory.
    whole = np.zeros((6, 24), np.uint8)
    whole[1:, 8:10] = [5, 10]
    whole[4, 9] = 11
    whole[5, 16:18] = [1, 1]
    cuts = np.zeros((6, 24), np.uint8)
    cuts[:, 4] = 1
    cuts[3, 4] = 2
    cuts[:, 8] = 1
    cuts[2, 8:10] = [4, 10]
    cuts[5, 16] = 1
    off = np.array([0, 0, 2, 3, 4, 5, 6], np.int32)
    values = np.zeros((2, 96, 16), np.float32)
    values[:, :3, 0] = [[62, 50, 30], [50, 26, 14]]
    values[:, :3, 1] = 100 - values[:, :3, 0]
    values[:, :3, 2] = 100
    values[:, :3, 3] = [0.6, 0.3, 0.1]
    values[:, :3, 6:10] = [6, 1, 0, 1]

    def table(index, start):
        return SimpleNamespace(
            index=np.array(index, np.int32),
            start=np.array(start),
            whole=whole,
            cuts=cuts,
            cut_off=off,
            values=values,
        )

    a = table([[1, 1], [2, 0]], [0, 4, 5])
    a.alias = np.array([0, 0, 0, 0, 1], np.int32)
    a.levels = 2
    b = table([[2, 0, 5], [1, 3, 0], [1, 4, 0], [5, 2, 0]], [0, 3, 4])
    return a, b


@pytest.mark.slow(reason="Compile exact ladder grouping and direct projection")
def test_old_signatures_reused_at_exact_direction_order_parent_and_owner():
    a, b = _inputs()
    old = np.concatenate([marks.moments(marks.fit_groups(a, q)[1], a.values[q])[0] for q in range(2)])
    count, row, additional = project._part(a, b, np.arange(2), False)
    assert count[1:4].tolist() == [7, 5, 5]
    assert row.tolist() == [-1, -2, 0, 0, -3, 0, 0, -4, -5, 1]
    # Each virtual profile is projected directly as an independent oracle.
    labels = [q for q in range(2) for _ in range(b.start[q], b.start[q + 1])]
    expected = []
    for i, q in enumerate(labels):
        alias, groups = marks.fit_groups(b, i)
        x = b.values[q].copy()
        x[:3, 6] = 9 + i
        expected.append(marks.moments(groups, x)[0][alias])
    lookup = np.where(row < 0, len(old) - 1 - row, row)
    np.testing.assert_array_equal(np.concatenate((old, additional))[lookup], np.concatenate(expected))
    a.alias[0] = 1
    with pytest.raises(ValueError, match="alias order"):
        project._owner(a, b, 0)


def test_carrier_must_be_constant_inside_scan_even_on_unseen_keys():
    _, b = _inputs()
    owner = np.array([0, 0, 0, 1])
    code = np.zeros((4, 96), np.uint8)
    code[:, :3] = 9
    project._check_carrier(b.values, owner, code)
    code[1, 1] = 6
    with pytest.raises(ValueError, match="carrier"):
        project._check_carrier(b.values, owner, code)


@pytest.mark.slow(reason="Compile candidate-internal primary classification")
def test_primary_multiplicity_obeys_exact_directed_partition_and_bond_order():
    from scripts.discovery import path_primary_issue as counts

    whole = np.zeros((2, 24), np.uint8)
    whole[1, 8:10] = [6, 14]
    whole[1, 16] = 4
    cuts = np.zeros((6, 24), np.uint8)
    cuts[:, 4] = [1, 1, 1, 2, 1, 1]
    cuts[:, 8:10] = [[1, 3], [5, 11], [1, 3], [1, 3], [3, 7], [1, 3]]
    cuts[:, 16] = [0, 4, 0, 0, 2, 1]
    a = counts.Geometry(
        np.array([-1, 4], np.int32),
        whole.view(np.uint64),
        np.array([0, 0, 6], np.int32),
        cuts.view(np.uint64),
    )
    out = np.zeros(6, np.uint8)
    counts._counts(a, np.zeros(2, bool), 0, 2, out)
    np.testing.assert_array_equal(out, [3, 3, 3, 1, 2, 1])
    assert counts.verify(a, out, [0, 1]) == 12
    different = cuts.copy()
    different[1, 4] = 3
    b = a._replace(cut=different.view(np.uint64))
    with pytest.raises(ValueError, match="order"):
        counts._reuse(a, b, out, np.zeros_like(out), np.zeros(2, bool))


def test_raw_cut_addressing_preserves_repeats_and_terminal_padding():
    import torch

    from scripts.discovery.path_ladder_virtual import Primary

    index = torch.tensor([[1, 2], [0, 1], [0, 0]], dtype=torch.int32)
    off = torch.tensor([0, 0, 1, 3], dtype=torch.int32)
    store = SimpleNamespace(
        index=index,
        width=2,
        cuts=range(3),
        raw_off=off,
        c_off=torch.tensor([0, 1, 3, 3, 4, 4, 4], dtype=torch.int32),
    )
    primary = Primary(store, torch.tensor([3, 1, 2], dtype=torch.uint8))
    ids = torch.tensor([0, 1, 0, 2], dtype=torch.int32)
    b = SimpleNamespace(
        candidate=torch.tensor([0, 1, 1, 3, 4, 5, 5, 0], dtype=torch.int32), cut_live=torch.arange(8) < 7
    )
    expected = torch.tensor([3, 1, 2, 3, 3, 1, 2, 1], dtype=torch.float32).log().repeat_interleave(2)
    torch.testing.assert_close(primary(ids, b), expected)
