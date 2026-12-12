import numpy as np
import pytest
import torch

from casmi.inverse import cleavage_pack, cleavage_two_pack, path_reader
from scripts.discovery import observed_tail_power as trial


def _args(split=False, only_first=False):
    torch.manual_seed(41)
    n = 2 if split else 1
    m = 1 if only_first else 2
    whole = torch.zeros(n, 24, dtype=torch.uint8)
    slot = torch.arange(n, dtype=torch.int32)
    marks = torch.zeros(m, 8, dtype=torch.uint8)
    if n == 1 and m == 2:
        marks[1, 0] = 1
    edge = torch.arange(m, dtype=torch.int32) if n == 2 else torch.zeros(m, dtype=torch.int32)
    marks[1:, 2] = 1
    b = cleavage_pack.Batch(
        whole, whole, whole.new_zeros((n, 2, 4)), slot, slot >= 0, marks, edge, edge >= 0, torch.tensor(False)
    )
    ring = slot.repeat_interleave(2)
    k = cleavage_two_pack.Batch(
        whole,
        whole.new_zeros((n, 2)),
        whole[ring],
        whole.new_zeros((len(ring), 2, 4)),
        ring,
        torch.zeros_like(ring),
        ring >= 0,
        marks,
        edge,
        2 * n + 4 * edge[:, None] + torch.tensor([[0, 3]], dtype=torch.int32),
        edge >= 0,
        torch.tensor(False),
    )
    sides = torch.randn(1, 2, 32).repeat(n, 1, 1)
    roots = torch.randn(2, 2, 16).repeat(n, 1, 1)
    env = torch.randn(2, 2, 32).repeat(n, 1, 1)
    extra = torch.randn(2, 2, 16)
    signals = torch.randn(2, 32)
    peaks = torch.zeros(n, 96, 16)
    peaks[edge, marks[:, 0].long(), :10] = torch.tensor(
        [120.0, 300.0, 420.0, 0.01, 15.0, 0.0, 6.0, 1.0, 1.0, 2.0]
    )
    return (
        (b, sides, signals[:m], torch.full((n,), 2.0), 1, 96),
        peaks,
        None,
        path_reader.Second(k, roots, env, extra[:m], signals[:m]),
    )


@torch.no_grad()
def test_shared_messages_match_unsplit_and_zero_reference():
    torch.manual_seed(1)
    model = path_reader.Reader("independent")
    original = _args()
    base = model(*_args(only_first=True))
    full = model(*original)
    output = trial.score(
        model,
        _args(split=True),
        torch.ones(2, 96, dtype=torch.uint8),
        torch.tensor([0, 1]),
        torch.tensor([0, 0]),
        torch.tensor([0, -1]),
        1,
    )
    torch.testing.assert_close(output[0], base)
    for key in ("all", "repeat", "first"):
        torch.testing.assert_close(output[trial.ARMS.index(key)], full)
    torch.testing.assert_close(output[trial.ARMS.index("other")], base)
    identity = trial.score(
        model,
        _args(split=True),
        torch.ones(2, 96, dtype=torch.uint8),
        torch.tensor([0, 1]),
        torch.tensor([0, 0]),
        torch.tensor([0, -1]),
        1,
        split=True,
    )
    torch.testing.assert_close(identity[trial.ARMS.index("all")], full)
    torch.testing.assert_close(identity[trial.ZERO], base)
    no_append = trial.score(
        model,
        original,
        torch.ones(1, 96, dtype=torch.uint8),
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([0]),
        1,
    )
    torch.testing.assert_close(no_append, full.expand_as(no_append))


def test_owner_exposure_cap_and_no_feedback():
    weights = torch.ones((3, 96))
    assignment = torch.tensor([0, 0, 1])
    weight, alpha = trial.masses(
        weights, weights, torch.ones(3, 96, dtype=torch.uint8), torch.tensor([0, 1, 0]), assignment, 2
    )
    assert weight[1, :, trial.ARMS.index("power")].sum() == 24
    assert weight[1, :, trial.ARMS.index("all")].sum() == 96
    assert weight[1, :, trial.ARMS.index("no_feedback")].sum() == 24
    assert not alpha[1, :, trial.ARMS.index("no_feedback")].any()
    assert torch.all(weight[0] == 1) and torch.all(weight[2] == 1)


def test_schedule_pins_all_page_groups():
    cost = np.array([[2, 3, 4, 5], [1, 0, 5, 5], [2, 1, 4, 2], [2, 8, 4, 1], [1, 1, 5, 1]])
    origin = np.array([0, 0, 1], np.int32)
    order = np.array([1, 0], np.int32)
    first, second = trial.schedule(cost, origin, order, target=1)
    assert first.ids.tolist() == [1, 4] and second.ids.tolist() == [0, 2, 3]
    assert second.shift.tolist() == [0, -2, -4]
    cost[2, 0] = 3
    with pytest.raises(ValueError):
        list(trial.schedule(cost, origin, order))


@torch.no_grad()
def test_native_partition_and_restoration():
    from scripts.discovery import observed_tail_power_native as native

    torch.manual_seed(53)
    model = path_reader.Reader("independent")
    plain = _args()
    exposure = model.exposure(plain[1])
    target = model(*plain)
    for split in (False, True):
        x, size = native.form(model, plain, None, split=split)
        pool = trial.cleavage.pool(x.side, x.sent, size)
        y = native.source(model, x, pool, exposure, split=split)
        torch.testing.assert_close(y, target, atol=0, rtol=0)
    labels = torch.arange(5 * 96)
    assert torch.equal(native.partition(labels, 5).sort().values, labels)


def test_full_owner_windows_exclude_masked_duplicate():
    from scripts.discovery import observed_tail_power_native as native

    cost = np.array([[2, 3, 4, 5], [1, 0, 5, 5], [2, 1, 4, 2], [2, 8, 4, 1], [1, 13, 5, 1]])
    origin = np.array([0, 0, 1], np.int32)
    order = np.array([1, 0, 1], np.int32)
    old, a, b = native.plans(cost, origin, order, np.array([True, True, False]), (1, 2, 3, 4), target=74)
    assert old.ids.tolist() == [1, 0, 1]
    assert a.ids.tolist() == [4] and b.ids.tolist() == [2, 3]
    assert a.group.tolist() == [0] and b.group.tolist() == [1, 1]
    assert b.shift.tolist() == [1, -1]
