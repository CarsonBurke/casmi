import torch

from casmi.checkpoint import Checkpointer, save_atomic


def test_checkpointer_saves_when_due_or_forced(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("casmi.checkpoint.time.monotonic", lambda: clock[0])
    step = [0]
    ck = Checkpointer(tmp_path / "last.pt", lambda: {"step": step[0]}, minutes=5)
    ck.maybe_save()
    assert not (tmp_path / "last.pt").exists()
    clock[0], step[0] = 301.0, 7
    ck.maybe_save()
    assert torch.load(tmp_path / "last.pt")["step"] == 7
    step[0] = 8
    ck.maybe_save()  # not due again yet
    assert torch.load(tmp_path / "last.pt")["step"] == 7
    ck.maybe_save(force=True)
    assert torch.load(tmp_path / "last.pt")["step"] == 8
    assert not (tmp_path / "last.pt.tmp").exists()


def test_save_atomic_replaces(tmp_path):
    save_atomic({"a": 1}, tmp_path / "x.pt")
    save_atomic({"a": 2}, tmp_path / "x.pt")
    assert torch.load(tmp_path / "x.pt") == {"a": 2}
