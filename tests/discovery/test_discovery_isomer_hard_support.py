"""Exact finite synthetic candidate sets with no database or training reads."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import isomer_hard_support_issue as build


def _rank(fp, anchors, blocked=()):
    shape = (len(anchors), build.H)
    near = np.full(shape, -1, np.int64)
    scores = np.full(shape, -1.0, np.float64)
    counts = np.zeros((len(anchors), 2), np.int32)
    build._rank(
        fp, anchors, np.arange(len(anchors)), 0, len(fp), np.asarray(blocked, np.int64), near, scores, counts
    )
    return near, scores, counts


def test_exact_threshold_and_tie_order_with_filtered_witness():
    fp = np.zeros((6, 32), np.uint64)
    for i, n in enumerate((20, 16, 13, 16, 12, 8)):
        fp[i, 0] = 2**n - 1
    near, scores, counts = _rank(fp, fp[:1], (0,))
    assert near[0, :5].tolist() == [1, 3, 2, 4, 5]
    assert scores[0, :3].tolist() == [0.8, 0.8, 0.65]
    assert counts.tolist() == [[3, 2]]


def test_round_robin_prioritizes_distinct_first_choices():
    nearest = np.vstack([np.arange(16), np.arange(16, 32), np.arange(16)])
    scores = np.vstack([np.linspace(0.99, 0.8, 16), np.linspace(0.79, 0.6, 16), np.linspace(0.89, 0.7, 16)])
    take = build._select(np.ones(16, np.int16), np.arange(32, 64), nearest, scores, 64)
    assert np.array_equal(take[:16], np.array([0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]))
    assert len(np.unique(take)) == 32 and (take[16:] >= 32).all()
    assert np.array_equal(
        take, build._select(np.ones(16, np.int16), np.arange(32, 64), nearest[::-1], scores[::-1], 64)
    )


@pytest.mark.parametrize("n", [0, 3, 16, 17, 31, 32, 33, 64])
def test_exact_budget_tail_support_and_coverage(n):
    fp = np.zeros((n, 32), np.uint64)
    fp[:, 0] = np.arange(1, n + 1)
    anchors = np.zeros((1, 32), np.uint64)
    anchors[0, 0] = 63
    near, scores, counts = _rank(fp, anchors)
    address = np.arange(min(32, n), dtype=np.int64)
    bits = np.zeros((len(address), 1152), np.uint8)
    bits[:, :256] = fp[address].view(np.uint8)
    bits.flags.writeable = False
    bank = SimpleNamespace(
        population=np.array([n]),
        address=address,
        off=np.array([0, len(address)]),
        formula=np.ones((1, 16), np.int16),
        group=np.array([0], np.int32),
        bits=bits,
    )
    data = build.layout(bank, near, scores, np.array([0]), np.array([0, 1]))
    h = min(n, 16)
    assert np.array_equal(data["address"][:h], near[0, :h])
    assert len(np.unique(data["address"])) == min(n, 32)
    assert (data["route"][h:] >= 0).all()
    assert (data["log_weight"][:h] == 0).all()
    if n > 16:
        assert np.exp(data["log_weight"][h:]).sum() == pytest.approx(n - h)
    if n:
        fresh = np.zeros((len(data["delta"]), 1152), np.uint8)
        fresh[:, :256] = fp[data["delta"]].view(np.uint8)
        fit = np.zeros((1, 1152), np.uint8)
        fit[0, :256] = anchors[0].view(np.uint8)
        report = build.summary(anchors, bank, data, fresh, scores[:, 0], counts, fit)
        assert report["mixed_maximum"] == 1
        assert report["mixed_full_ties"] == int(n >= 63)


@pytest.fixture
def shared():
    from scripts.discovery import isomer_hard_support as support

    base = SimpleNamespace(
        address=np.arange(32),
        population=np.array([64]),
        native=np.array([65]),
        rep_start=np.array([0]),
        off=np.array([0, 32]),
        bits=np.arange(32 * support.WIDTH, dtype=np.uint8).reshape(32, -1),
    )
    arrays = dict(
        address=np.r_[np.arange(32, 40), np.arange(24)],
        route=np.r_[-1 - np.arange(8), np.arange(24)].astype(np.int32),
        hard_count=np.array([16], np.int32),
        log_weight=np.r_[np.zeros(16), np.full(16, np.log(3))].astype(np.float32),
        delta=np.arange(32, 40),
    )
    return base, arrays


def test_interleaved_bits_use_shared_addresses(shared):
    from scripts.discovery import isomer_hard_support as s

    base, arrays = shared
    s._validate(base, arrays)
    fresh = np.full((8, s.WIDTH), 37, np.uint8)
    blocks = s.BitRows(base.bits, fresh, arrays["route"])
    assert len(blocks) == 32 and blocks.shape == (32, 1152)
    assert np.array_equal(blocks[:10], np.vstack([fresh, base.bits[:2]]))
    assert np.array_equal(blocks[9], base.bits[1])
    assert blocks[:0].shape == (0, 1152)


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("address", 1, 80),
        ("address", 2, 33),
        ("route", 0, -2),
        ("route", 17, -1),
        ("delta", 7, 66),
        ("hard_count", 0, 15),
        ("log_weight", 5, 1.0),
        ("log_weight", 21, 0.0),
    ],
)
def test_no_reassignment_of_old_rows_tail_or_probabilities(shared, field, index, value):
    from scripts.discovery import isomer_hard_support as s

    base, arrays = shared
    arrays[field][index] = value
    with pytest.raises(ValueError):
        s._validate(base, arrays)


def test_independent_ranks_and_scores_with_randomized_bitsets():
    gen = np.random.default_rng(42)
    fp = gen.integers(0, 2**64 - 1, size=(90, 32), dtype=np.uint64)
    anchors = fp[[9, 17, 68]].copy()
    excluded = np.array([2, 9, 17, 31, 32, 68, 78])
    near, scores, counts = _rank(fp, anchors, excluded)
    available = np.delete(np.arange(len(fp)), excluded)
    for i, a in enumerate(anchors):
        rows = fp[available]
        sim = np.bitwise_count(rows & a).sum(1) / np.bitwise_count(rows | a).sum(1)
        best = np.argsort(-sim, kind="stable")[:16]
        assert np.array_equal(near[i], available[best])
        assert np.array_equal(scores[i], sim[best])
        assert counts[i].tolist() == [int((sim >= x).sum()) for x in (0.65, 0.80)]
