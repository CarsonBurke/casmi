"""`casmi.omni.startup`: staged warmup batches round-trip and refuse a changed file or a wrong buffer, and the
warm steps are the first step of each bucket, as `Run.prewarm` chose them before staging."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.omni import startup


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(startup, "binding", lambda cfg: {"format": 1, "config": {"x": 1}})
    c = startup.Cache(tmp_path, cfg=None)
    c.path.mkdir()
    return c


def test_staged_batches_round_trip(cache):
    bufs = {"train-1-0": torch.arange(16, dtype=torch.uint8), "train-1-7": torch.full((16,), 3, dtype=torch.uint8)}
    cache.save_batches("train-0", lambda: iter(bufs.items()), cfg=None)
    w = cache.open_batches("train-0")
    for name, buf in bufs.items():
        assert torch.equal(w.load(name, 16), buf)
    cache.save_batches("train-0", lambda: pytest.fail("a staged group is not packed again"), cfg=None)


def test_a_changed_or_misshapen_batch_is_refused(cache):
    cache.save_batches("readers", lambda: iter({"reader-0-0": torch.zeros(8, dtype=torch.uint8)}.items()), cfg=None)
    w = cache.open_batches("readers")
    with pytest.raises(ValueError, match="wrong static buffer"):
        w.load("reader-0-0", 9)
    f = cache.path / "readers/reader-0-0.npy"
    np.save(f, np.ones(8, np.uint8))
    os.utime(f, ns=(1, 1))
    with pytest.raises(ValueError, match="changed"):
        w.load("reader-0-0", 8)


def test_a_group_is_bound_to_its_plan(cache, tmp_path, monkeypatch):
    cache.save_batches("train-0", lambda: iter({"a": torch.zeros(4, dtype=torch.uint8)}.items()), cfg=None)
    monkeypatch.setattr(startup, "binding", lambda cfg: {"format": 1, "config": {"x": 2}})
    other = startup.Cache(tmp_path, cfg=None)
    other.path.mkdir()
    (other.path / "train-0").symlink_to(cache.path / "train-0")
    with pytest.raises(ValueError, match="different plan"):
        other.open_batches("train-0")


def test_warm_steps_are_each_buckets_first_step():
    plan = SimpleNamespace(comb_bucket=np.array([2, 0, 2, 1, 0, 1]))
    # Before staging: np.unique over the phase's buckets, each at its first step in the phase.
    for start, stop in ((0, 6), (2, 6), (4, 5)):
        buckets = plan.comb_bucket[start:stop]
        expect = [(b, start + int(np.flatnonzero(buckets == b)[0])) for b in np.unique(buckets).tolist()]
        assert list(startup.warm_steps(plan, start, stop, True)) == expect
    assert list(startup.warm_steps(plan, 3, 6, False)) == [(0, 3)]  # no rank: one shape, the phase's first step


def test_phases_start_at_the_cursor():
    cfg = SimpleNamespace(boundary=10, steps=30, arm="full")
    assert startup.phases(cfg) == [("A", 0, 10, True), ("B", 10, 30, False)]
    assert startup.phases(cfg, 14) == [("A", 14, 10, True), ("B", 14, 30, False)]
