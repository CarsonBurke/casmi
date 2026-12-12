"""Exact exposure, graph sharing and device-transfer schedule contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_mix as mix
from scripts.discovery import deployment_mix_plan as planning
from scripts.discovery import deployment_mix_schedule as scheduling


def test_balanced_stripes_and_complete_schedule_match_both_realized_cost_axes():
    rng = np.random.default_rng(7)
    for left, right, k in [
        (8, 3, 10),
        (60, 33, 8),
        (0, 21, 2),
        (11, 11, 10),
        (31, 0, 7),
        (82, 98, 12),
        (110, 11, 10),
    ]:
        n = left + right
        costs = rng.integers(0, 10000, (n, 4))
        rates = np.ones(n)
        plan = scheduling.schedule(costs, left, rates, epochs=3, batch=k)
        assert plan.counts == (left, right)
        assert np.all(costs[plan.order].sum(axis=2) <= plan.cap)
        combined = (costs[:, :2] + costs[:, 2:])[plan.order].sum(axis=2)
        assert np.all(combined <= plan.sentinel)
        for epoch, active in zip(plan.order, plan.valid, strict=True):
            assert np.ptp((active & (epoch < left)).sum(1)) <= 1
            assert np.ptp((active & (epoch >= left)).sum(1)) <= 1
            np.testing.assert_array_equal(np.sort(epoch[active]), np.arange(n))


def test_sampling_weights_and_outside_diagnostic_are_explicit():
    index = np.array([[0, 0], [1, 0], [1, 3], [3, 4], [3, 5], [6, 7]], np.int32)
    targets = np.array([2, 0, 1, 2, 0, 1])
    weights = np.array([1.4, 2.0, 1.0, 0.0, 1.1, 0.0])
    p, r = scheduling.select(index, targets, 1.0, None, False)
    np.testing.assert_array_equal(p, [2, 4, 5])
    p, r = scheduling.select(index, targets, 2.0, weights, True)
    np.testing.assert_array_equal(p, [0, 1, 2, 4])
    np.testing.assert_allclose(r, [2.8, 4.0, 2.0, 2.2])
    plan = scheduling.schedule(np.ones((len(r), 4)), 2, r, epochs=4, batch=3)
    for epoch, valid in zip(plan.order, plan.valid, strict=True):
        counts = np.bincount(epoch[valid], minlength=len(r))
        assert np.all(counts >= np.floor(r)) and np.all(counts <= np.ceil(r))
    with pytest.raises(ValueError):
        scheduling.select(index, targets, 1.0, -weights, False)
    with pytest.raises(ValueError):
        scheduling.select(index, np.zeros(6, np.int64), 1.0, None, False)


def source(sid, index, offset):
    sid = np.asarray(sid, np.int32)
    index = np.asarray(index, np.int32)
    # The same graph has the same boundaries. Events must differ by owner.
    cuts = (sid + 1) % 3
    rings = (sid + 1) % 4
    one = planning.offsets(cuts)
    two = planning.offsets(rings)
    pos = np.where(index > 0, index + offset, 0)
    first = planning.offsets(pos)
    second = planning.offsets(2 * pos)
    return SimpleNamespace(
        bridge=SimpleNamespace(
            sid=sid,
            index=index,
            cut_off=one,
            hit_off=first,
            whole=sid[:, None].copy(),
            cuts=np.repeat(sid, cuts),
            hits=offset + np.arange(first[-1], dtype=np.int32),
        ),
        two=SimpleNamespace(
            ring_off=two,
            off=second,
            exposure=rings[:, None],
            ring=np.repeat(sid, rings),
            hits=offset + np.arange(second[-1], dtype=np.int32),
        ),
    )


def test_distinct_owner_incidence_survives_identical_addresses_with_sparse_reindexing():
    a = source([-1, 3, 7, 8], [[1, 2], [2, 0], [3, 1]], 1)
    b = source([-1, 3, 5, 8, 11], [[1, 3], [4, 3], [3, 2]], 2)
    inputs = (a, b)
    picks = (np.array([0, 2]), np.array([0, 2]))
    s = planning.layout(inputs, picks)
    assert s.repeated == 2
    np.testing.assert_array_equal(s.index, [[1, 2], [3, 1], [1, 3], [3, 4]])
    transfer = mix.Transfer(device="cpu", size=128)
    ids = transfer.gather(inputs, s.draws, lambda x: x.bridge.sid).numpy()
    np.testing.assert_array_equal(ids, [-1, 3, 7, 8, 5])
    cuts = transfer.gather(inputs, s.draws, lambda x: x.bridge.cuts, lambda x: x.bridge.cut_off).numpy()
    np.testing.assert_array_equal(cuts, np.repeat(ids, np.diff(s.cut_off)))
    hits = transfer.gather(inputs, s.picks, lambda x: x.two.hits, lambda x: x.two.off[::2]).numpy()
    expected = np.concatenate(
        [
            x.two.hits[x.two.off[2 * i] : x.two.off[2 * i + 2]]
            for x, rows in zip(inputs, picks, strict=True)
            for i in rows
        ]
    )
    np.testing.assert_array_equal(hits, expected)
    np.testing.assert_array_equal(s.costs[:, 3], np.diff(s.e_off[::2]))
    np.testing.assert_array_equal(s.costs[:, 0], np.diff(s.cut_off)[s.index].sum(1))
    assert int(s.e_off[-1]) == len(hits)
    b.bridge.whole[1, 0] += 5
    with pytest.raises(ValueError, match="shared"):
        planning.layout(inputs, picks)


def test_reschedule_supplement_then_restore_uniform_without_reloading():
    table = mix.Table.__new__(mix.Table)
    table.n_fit = 3
    table.ordinals = np.array([0, 2, 4, 1, 3])
    table._costs = np.arange(20).reshape(5, 4)
    table.proof = dict(all=[5, 5])
    order, valid, cap = table.reschedule(fit_weight=0.0, batch=3)
    assert table.proof["counts"] == [0, 2]
    assert cap == table.sentinel and np.all(order >= table.n_fit)
    assert np.all(valid.sum((1, 2)) == 2)
    table.reschedule(fit_weights=[1, 2, 3, 4, 5], batch=3)
    assert table.proof["counts"] == [9, 2]
    order, valid, cap = table.reschedule(batch=3)
    assert table.proof["counts"] == [3, 2]
    for epoch, active in zip(order, valid, strict=True):
        np.testing.assert_array_equal(np.sort(epoch[active]), np.arange(5))
    with pytest.raises(ValueError):
        table.reschedule(fit_weight=0.0, supplement_weight=0.0)


def test_transfer_rejects_out_of_range_or_repeated_rows_and_zero_capacity():
    x = np.arange(6, dtype=np.int32)
    transfer = mix.Transfer(device="cpu", size=32)
    for rows in ([0, 6], [3, 3], [-1, 1], [4, 2]):
        with pytest.raises(ValueError, match="axis"):
            transfer.join([(x, None, np.array(rows))], [2])
    tiny = mix.Transfer(device="cpu", size=2)
    with pytest.raises(ValueError, match="staging"):
        tiny.join([(x, None, np.array([1]))], [1])
