"""Asynchronous checkpoint writes: snapshots, order, schedule, what follows a write, failures."""

import collections
import json
import threading
from functools import partial

import pytest
import torch

from casmi.checkpoint import Checkpointer, save_atomic, to_cpu
from casmi.forward.train import publish_run_state


def test_writes_snapshot_the_state_at_the_call_in_order(tmp_path):
    w = torch.zeros(1000, 1000)
    ckpt = Checkpointer(tmp_path / "last.pt", lambda: {"w": w, "rng": torch.get_rng_state(), "step": int(w[0, 0])}, 60.0)
    for step in range(3):
        w.fill_(step)
        ckpt.maybe_save(force=True)
        ckpt.save({"model": {"w": w}, "step": step}, tmp_path / f"best{step}.pt")
        w.fill_(-1)  # changed while the write may still be in flight
    ckpt.close()
    last = torch.load(tmp_path / "last.pt", weights_only=False)
    assert last["step"] == 2 and (last["w"] == 2).all()
    for step in range(3):
        assert (torch.load(tmp_path / f"best{step}.pt")["model"]["w"] == step).all()
    assert not list(tmp_path.glob("*.tmp"))


def test_saves_when_due_or_forced(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("casmi.checkpoint.time.monotonic", lambda: clock[0])
    step = [0]
    ckpt = Checkpointer(tmp_path / "last.pt", lambda: {"step": step[0]}, minutes=5)
    assert not ckpt.maybe_save()
    clock[0], step[0] = 301.0, 7
    assert ckpt.maybe_save()
    step[0] = 8
    assert not ckpt.maybe_save()  # not due again yet
    ckpt.close()
    assert torch.load(tmp_path / "last.pt")["step"] == 7
    ckpt = Checkpointer(tmp_path / "last.pt", lambda: {"step": step[0]}, minutes=5)
    assert ckpt.maybe_save(force=True)
    ckpt.close()
    assert torch.load(tmp_path / "last.pt")["step"] == 8


def test_then_runs_only_after_its_write_is_in_place(tmp_path, monkeypatch):
    """What announces a checkpoint (a run's state file) never gets ahead of it, and runs only for a write."""
    import casmi.checkpoint as checkpoint

    release = threading.Event()
    write = checkpoint.save_atomic

    def slow_write(obj, path):
        release.wait(10)
        write(obj, path)

    monkeypatch.setattr(checkpoint, "save_atomic", slow_write)
    seen = []
    ckpt = Checkpointer(tmp_path / "last.pt", lambda: {"step": 3}, minutes=60)
    assert not ckpt.maybe_save(then=lambda: seen.append("not due"))
    assert ckpt.maybe_save(force=True, then=lambda: seen.append(torch.load(tmp_path / "last.pt")["step"]))
    assert seen == [] and not (tmp_path / "last.pt").exists()  # the write is held back; so is what follows it
    release.set()
    ckpt.close()
    assert seen == [3]


def test_the_run_state_names_only_a_durable_checkpoint(tmp_path, monkeypatch):
    """The trainer's announcement (`publish_run_state` as `then`) waits for its `last.pt`."""
    import casmi.checkpoint as checkpoint

    release = threading.Event()
    write = checkpoint.save_atomic
    monkeypatch.setattr(checkpoint, "save_atomic", lambda obj, path: (release.wait(10), write(obj, path)))
    state = {"status": "paused", "step": 5, "epoch": 0, "in_epoch": 5, "in_part": 0, "best": 1.5, "evaluations": [1]}
    ckpt = Checkpointer(tmp_path / "last.pt", lambda: {"step": 5}, minutes=60)
    ckpt.maybe_save(force=True, then=partial(publish_run_state, tmp_path, state, 10, "val_ll"))
    assert not (tmp_path / "run_state.json").exists()
    release.set()
    ckpt.close()
    assert torch.load(tmp_path / "last.pt")["step"] == 5
    assert json.loads((tmp_path / "run_state.json").read_text())["step"] == 5


def test_a_new_write_waits_for_the_previous(tmp_path, monkeypatch):
    """At most one snapshot waits besides the live state: `save` reaps the write before it."""
    import casmi.checkpoint as checkpoint

    release, started = threading.Event(), threading.Event()
    write = checkpoint.save_atomic

    def held_write(obj, path):
        started.set()
        release.wait(10)
        write(obj, path)

    monkeypatch.setattr(checkpoint, "save_atomic", held_write)
    ckpt = Checkpointer(tmp_path / "last.pt", lambda: {"step": 0}, minutes=60)
    ckpt.save({"step": 0}, tmp_path / "a.pt")
    started.wait(10)
    second = threading.Thread(target=ckpt.save, args=({"step": 1}, tmp_path / "b.pt"))
    second.start()
    second.join(0.2)
    assert second.is_alive() and len(ckpt._pending) == 1  # blocked on the first write, nothing new queued
    release.set()
    second.join(10)
    ckpt.close()
    assert torch.load(tmp_path / "b.pt")["step"] == 1


def test_a_failed_write_raises_and_is_reported_when_it_fails(tmp_path, capfd):
    ckpt = Checkpointer(tmp_path / "missing" / "last.pt", lambda: {"step": 0}, 60.0)
    ckpt.maybe_save(force=True, then=lambda: pytest.fail("ran after a failed write"))
    with pytest.raises(RuntimeError, match="does not exist"):
        ckpt.close()
    assert "checkpoint write of" in capfd.readouterr().err


def test_to_cpu_keeps_container_types_and_state_dict_metadata():
    sd = torch.nn.Linear(2, 2).state_dict()
    snap = to_cpu(sd)
    assert type(snap) is type(sd) and snap._metadata == sd._metadata
    sd["weight"].add_(1)
    assert not torch.equal(snap["weight"], sd["weight"])  # a copy, not a view
    pair = collections.namedtuple("Pair", "a b")(torch.ones(1), [torch.zeros(1), (torch.ones(1),)])
    out = to_cpu(pair)
    assert type(out) is type(pair) and type(out.b) is list and type(out.b[1]) is tuple
    counts = to_cpu(collections.defaultdict(list, {"x": torch.ones(1)}))
    assert counts.default_factory is list


def test_save_atomic_replaces(tmp_path):
    save_atomic({"a": 1}, tmp_path / "x.pt")
    save_atomic({"a": 2}, tmp_path / "x.pt")
    assert torch.load(tmp_path / "x.pt") == {"a": 2}
    assert not (tmp_path / "x.pt.tmp").exists()
