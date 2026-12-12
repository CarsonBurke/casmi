"""Synthetic cutoff ties and independent, unpadded full-scan scoring."""

import numpy as np
import pytest
import torch

from casmi.v35.choice import ARMS, PeakCompetition
from scripts.discovery.direct_issue import shortlist
from scripts.v35 import choice_plan, features, live_model, train, wide_plan


def axes(width, peaks):
    return np.r_[0, np.cumsum(width)], np.r_[0, np.cumsum(np.repeat(peaks, width))]


def test_mixed_roster_preserves_signed_batches_and_visits_every_address_once():
    rng = np.random.default_rng(17)
    width = np.r_[rng.integers(1, 70, 170), 1, 41, 42, 43, 48, 96, 97, 257, 2048]
    ions = rng.integers(0, 49, len(width))
    start, off = axes(width, ions)
    signed = np.flatnonzero(width <= 42)
    narrow = axes(width[signed], ions[signed])
    expected = choice_plan.plan(*narrow)
    assert wide_plan.DEFAULT_BUDGET == train.BUDGET
    batches = wide_plan.plan(start, off)
    for a, b, c in zip(expected, wide_plan.plan(*narrow), batches[: len(expected)], strict=True):
        np.testing.assert_array_equal(b, a)
        np.testing.assert_array_equal(c, signed[a])
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(len(width)))
    slots, peaks = [], []
    for ids in batches:
        s, p = wide_plan.boundaries(start, off, ids)
        assert s.shape == (len(ids), width[ids].max()) and s.size <= train.BUDGET
        assert p.shape == (*s.shape, max(1, ions[ids].max()))
        for scan, row, block in zip(ids, s, p, strict=True):
            valid = np.arange(s.shape[1]) < width[scan]
            np.testing.assert_array_equal(row[valid], np.arange(start[scan], start[scan + 1]))
            assert (row[~valid] == -1).all() and (block[~valid] == -1).all()
            counts = (block >= 0).sum(1)
            np.testing.assert_array_equal(counts, valid * ions[scan])
            actual = block[block >= 0]
            np.testing.assert_array_equal(actual, np.arange(off[start[scan]], off[start[scan + 1]]))
            slots.append(row[valid])
            peaks.append(actual)
    np.testing.assert_array_equal(np.sort(np.concatenate(slots)), np.arange(start[-1]))
    np.testing.assert_array_equal(np.sort(np.concatenate(peaks)), np.arange(off[-1]))


def test_slot_cap_charges_padding_not_just_observed_positions_or_bucket_width():
    tape = axes([43, 48], [0, 0])
    assert len(wide_plan.plan(*tape, np.int64(96))) == 1
    assert len(wide_plan.plan(*tape, 95)) == 2
    with pytest.raises(ValueError, match="budget"):
        wide_plan.boundaries(*tape, [0, 1], budget=95)
    slots, peaks = wide_plan.boundaries(*tape, [0, 1], budget=96)
    assert slots.size == 96 and (slots[0, -5:] == -1).all()
    assert peaks.shape == (2, 48, 1) and (peaks == -1).all()
    exact = axes([43, 43], [1, 48])
    assert len(wide_plan.plan(*exact, 86)) == 1
    assert len(wide_plan.plan(*exact, 85)) == 2
    assert wide_plan.plan([0], [0]) == []


@pytest.mark.parametrize("budget", [0, -1, 43.0, True, np.bool_(True), None, 2**63])
def test_invalid_budgets_even_on_empty_tapes(budget):
    with pytest.raises(ValueError, match="budget"):
        wide_plan.plan([0], [0], budget)
    with pytest.raises(ValueError, match="budget"):
        wide_plan.boundaries([0, 1], [0, 0], [0], budget=budget)


def test_no_single_scan_overflow_or_dropped_tail():
    tape = axes([2049], [0])
    with pytest.raises(ValueError, match="budget"):
        wide_plan.plan(*tape)
    with pytest.raises(ValueError, match="budget"):
        wide_plan.boundaries(*tape, [0])
    assert wide_plan.plan(*tape, 2049)[0].tolist() == [0]
    assert wide_plan.boundaries(*tape, [0], budget=2049)[0][0, -1] == 2048
    for owners in ([-1], [1], [0, 0], [0.25]):
        with pytest.raises(ValueError):
            wide_plan.boundaries(*tape, owners, budget=4098)


@pytest.mark.parametrize("last", [0, 2, -1, 49])
def test_ion_alignment_checks_every_slot_including_wide_tail(last):
    start, off = axes([43], [1])
    off[-1] = off[-2] + last
    with pytest.raises(ValueError, match="equal counts"):
        wide_plan.plan(start, off)
    with pytest.raises(ValueError, match="equal counts"):
        wide_plan.boundaries(start, off, [0])


def tied_roster(ties):
    def key(i):
        return "A" * 12 + chr(65 + i // 26) + chr(65 + i % 26)

    search = [(key(i), 24 - i) for i in range(24)]
    search.extend((key(i), 0) for i in range(24, 24 + ties))
    search.append((key(99), -1))
    slate = shortlist(search, [key(i) for i in range(60, 76)])
    assert len(slate.keys) == 40 + ties and key(99) not in slate.keys
    assert (slate.search_rank[24 : 24 + ties] == 24 + (ties + 1) / 2).all()
    return len(slate.keys)


def grid(widths, counts):
    start, off = axes(widths, counts)
    rng = np.random.default_rng(317)
    obs = rng.random((off[-1], 16), dtype=np.float32)
    g = rng.standard_normal((start[-1], 4), dtype=np.float32)
    obs[:, 0] = 1
    obs[:, 6] = 0
    for i, count in enumerate(counts):
        a, b = start[i : i + 2]
        # Two different keys with identical physical measurements.
        g[a + 25] = g[a + 24]
        if count:
            block = obs[off[a] : off[b]].reshape(b - a, count, 16)
            block[:, :, 7] = rng.random(count)
            block[25] = block[24]
    obs[:, 14:] = np.repeat(g[:, 1::-1], np.diff(off), axis=0)
    return {"start": start, "ion_off": off, "obs": obs, "global": g}


def unpadded(data, a, b, models):
    off = data["ion_off"]
    length = int(off[a + 1] - off[a])
    count = b - a
    x = torch.zeros((1, count, max(1, length), 16))
    if length:
        x.copy_(torch.from_numpy(data["obs"][off[a] : off[b]]).view_as(x))
    g = torch.from_numpy(data["global"][a:b])[None]
    valid = torch.ones((1, count), dtype=torch.bool)
    peak = torch.full(x.shape[:3], length > 0, dtype=torch.bool)
    inputs = features.normalize(x, g, valid, peak)
    args = (*(t.double() for t in inputs), valid)
    return {k: model(*args)[0].numpy() for k, model in models.items()}


@torch.no_grad()
def test_direct_cutoff_ties_match_independent_complete_scan_scores(monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(914)
        models = {arm: PeakCompetition(arm).double().eval() for arm in ARMS}
    widths = [tied_roster(ties) for ties in (1, 3, 2, 8)]
    data = grid(widths, [4, 6, 2, 0])
    narrow = grid([41, 42], [1, 0])
    signed = live_model.score(models, narrow, "cpu")
    with pytest.raises(ValueError, match="42"):
        live_model.score(models, data, "cpu")
    # The opt-in is local to this test. No shared source file changes.
    monkeypatch.setattr(live_model, "prepare", wide_plan.prepare)
    result = live_model.score(models, data, "cpu")
    replay = live_model.score(models, narrow, "cpu")
    for arm in ARMS:
        assert signed[arm].tobytes() == replay[arm].tobytes()
    for a, b in zip(data["start"][:-1], data["start"][1:], strict=True):
        expected = unpadded(data, a, b, models)
        for arm in ARMS:
            actual = result[arm][a:b]
            np.testing.assert_allclose(actual, expected[arm], rtol=0, atol=1e-11)
            assert actual[24] == actual[25]
            np.testing.assert_array_equal(
                np.argsort(-actual, kind="stable"), np.argsort(-expected[arm], kind="stable")
            )
    a = data["start"][1]
    clipped = unpadded(data, a, a + 42, models)
    # The last rival really participates in earlier candidates' competition.
    assert np.max(np.abs(result["full"][a : a + 42] - clipped["full"])) > 1e-8


def test_prepare_rejects_training_and_checks_budget_before_device_work():
    data = grid([43], [0])
    with pytest.raises(ValueError, match="inference"):
        wide_plan.prepare(data, "cpu", training=True)
    with pytest.raises(ValueError, match="inference"):
        wide_plan.prepare(data | {"target": np.array([1])}, "cpu")
    with pytest.raises(ValueError, match="budget"):
        wide_plan.prepare(data, "invalid-device", budget=42)
    (batch,) = wide_plan.prepare(data, "cpu", budget=43)
    assert batch.target is None and batch.valid.all()
    assert batch.x.shape == (1, 43, 1, 16) and not batch.x.any()
