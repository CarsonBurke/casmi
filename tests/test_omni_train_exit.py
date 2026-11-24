"""A `train` stage exits nonzero only when a kill line stopped its run, so mlq's `--after-success` dependents don't
start on a run that never finished."""

from types import SimpleNamespace

import pytest

from casmi.omni import train as T


def _main_with(monkeypatch, status: str) -> None:
    args = SimpleNamespace(defer_read_warmup=False, time_first_step=False, startup_cache=None)
    monkeypatch.setattr(T, "parse", lambda: ("train", object(), args))
    monkeypatch.setattr(T, "use_expandable_segments", lambda: None)
    monkeypatch.setattr(T, "use_blocking_sync", lambda: None)  # a CUDA call: no device in a CPU job (cpujob)
    monkeypatch.setattr(T, "train", lambda cfg, **kw: {"status": status})
    T.main()


def test_killed_run_exits_with_exit_killed(monkeypatch):
    with pytest.raises(SystemExit) as e:
        _main_with(monkeypatch, "killed")
    assert e.value.code == T.EXIT_KILLED != 0


@pytest.mark.parametrize("status", ["done", "culled", "paused"])
def test_finished_culled_or_paused_run_exits_zero(monkeypatch, status):
    _main_with(monkeypatch, status)
