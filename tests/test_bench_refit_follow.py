import json
import subprocess

from scripts.bench import refit_evidence_run


def test_follow_outlasts_a_daemon_restart(monkeypatch):
    """A subscription the daemon closes exits 1 while the job still runs: follow again until the job is terminal."""
    states = iter(["running", "succeeded"])
    calls = []

    def run(args, **_):
        calls.append(args[1])
        if args[1] == "follow":
            return subprocess.CompletedProcess(args, 1 if len(calls) == 1 else 0)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"state": next(states)}))

    monkeypatch.setattr(refit_evidence_run.subprocess, "run", run)
    monkeypatch.setattr(refit_evidence_run.time, "sleep", lambda _: None)
    assert refit_evidence_run.follow(7).returncode == 0
    assert calls == ["follow", "show", "follow", "show"]


def test_follow_returns_a_terminal_failure(monkeypatch):
    def run(args, **_):
        if args[1] == "follow":
            return subprocess.CompletedProcess(args, 1)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"state": "cancelled"}))

    monkeypatch.setattr(refit_evidence_run.subprocess, "run", run)
    assert refit_evidence_run.follow(7).returncode == 1
