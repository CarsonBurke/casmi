"""Crash and concurrency checks on a synthetic prospective comparison."""

import hashlib
import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
from test_discovery_panel_grade import _private
from test_discovery_panel_issue import _groups, synthetic

from casmi.usage import Scope, process
from scripts.discovery import panel_grade as grade
from scripts.discovery import panel_issue, panel_once


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _forbidden():
    pytest.fail("private access forbidden")


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    with Scope(whole=True) as scope:
        base = tmp_path_factory.mktemp("panel-once").resolve()
        path, root = base / "ledger", base / "synthetic"
        rows = _private()
        custody = grade.Custody("a" * 64, panel_issue.grouping(_groups(grade.OWNERS, grade.SCANS)))
        registration = dict(custody=custody, target_sha=grade.target_digest(rows, custody))
        pin = panel_once.preregister(path, **registration)
        assert pin == _sha(path.read_bytes())
        issue_sha = synthetic(root, n=grade.OWNERS, scans=grade.SCANS)
        issue = panel_issue.load(root, issue_sha)
        # A re-signed spelling-index change with byte-identical scores and groups.
        doc = json.loads((root / "receipt.json").read_bytes())
        doc["lineage"]["index"] = "c" * 64
        changed = replace(issue, lineage=_canonical(doc["lineage"]), sha=_sha(_canonical(doc)))
        panel_issue.validate(changed, changed.sha)
        yield SimpleNamespace(
            path=path,
            root=root,
            plan_sha=pin,
            rows=rows,
            issue=issue,
            changed=changed,
            registration=registration,
        )
    print("Synthetic resource use", process(), scope.report())


def _replay(path, plan_sha, issue, read_private=_forbidden):
    return panel_once.grade_once(
        path, plan_sha=plan_sha, issue=issue, issue_sha=issue.sha, read_private=read_private
    )


def test_durable_reservation_concurrency_and_exact_replay(panel, monkeypatch):
    path, pin = panel.path, panel.plan_sha
    active, finish = Event(), Event()
    sync = []
    original = os.fsync

    def observe(fd):
        original(fd)
        if os.path.samestat(path.stat(), os.fstat(fd)):
            sync.append(path.read_bytes())

    monkeypatch.setattr(os, "fsync", observe)

    def read_private():
        active.set()
        assert finish.wait(timeout=5)
        return panel.rows

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_replay, path, pin, panel.issue, read_private)
        try:
            assert active.wait(timeout=5)
            assert sync == [path.read_bytes()] and stat.S_IMODE(path.stat().st_mode) == 0o400
            plan, reservation = sync[0].splitlines(keepends=True)
            assert _sha(plan) == pin and json.loads(reservation) == dict(plan=pin, issue=panel.issue.sha)
            for issue in (panel.issue, panel.changed):
                with pytest.raises(BlockingIOError):
                    _replay(path, pin, issue)
        finally:
            finish.set()
        result = future.result(timeout=5)

    assert type(result) is bytes
    report = json.loads(result)
    assert report["all"]["owners"] == 2600 and report["all"]["scans"] == 36094
    assert report["all"]["offered"] == 0 and report["all"]["empty"] == 1
    assert report["issue_sha256"] == panel.issue.sha
    assert report["target_sha256"] == panel.registration["target_sha"]
    assert not report["allow_evaluation"] and not report["allow_promotion"]
    assert not report["all_four_positive"]
    assert sync[1] == path.read_bytes() and len(sync) == 2
    assert panel.rows.owner[0].encode() not in sync[1]
    assert panel.rows.target[0].encode() not in sync[1]
    assert sync[1] == sync[0] + result + (_sha(sync[0] + result) + "\n").encode()
    for _ in range(2):
        assert _replay(path, pin, panel.issue) == result
        assert path.read_bytes() == sync[1]
    with pytest.raises(panel_once.Spent, match="Different issue"):
        _replay(path, pin, panel.changed)
    with pytest.raises(ValueError, match="changed issue"):
        _replay(path, pin, replace(panel.issue, treatment=panel.issue.direct))
    with pytest.raises(ValueError, match="external plan"):
        _replay(path, "e" * 64, panel.issue)


def test_no_access_on_invalid_public_inputs(panel, tmp_path):
    path = tmp_path / "ledger"
    pin = panel_once.preregister(path, **panel.registration)
    plan = path.read_bytes()
    with pytest.raises(FileExistsError):
        panel_once.preregister(path, **panel.registration)
    for bad in (None, "not a digest", pin.upper(), "d" * 64):
        with pytest.raises(ValueError):
            _replay(path, bad, panel.issue)
        with pytest.raises(ValueError):
            panel_once.grade_once(
                path, plan_sha=pin, issue=panel.issue, issue_sha=bad, read_private=_forbidden
            )
    forged = replace(panel.issue, direct=panel.issue.direct_cleared)
    with pytest.raises(ValueError, match="changed issue"):
        _replay(path, pin, forged)
    with pytest.raises(ValueError, match="callback"):
        _replay(path, pin, panel.issue, None)
    assert path.read_bytes() == plan and stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("field", ("acquisitions", "grouping"))
def test_custody_checked_before_callback_or_reservation(panel, tmp_path, field):
    path = tmp_path / "other"
    pins = panel.registration["custody"]._replace(**{field: "d" * 64})
    digest = grade.target_digest(panel.rows, pins)
    pin = panel_once.preregister(path, custody=pins, target_sha=digest)
    with pytest.raises(ValueError, match="custody"):
        _replay(path, pin, panel.issue)
    assert _sha(path.read_bytes()) == pin


def test_reject_signed_subset_with_independently_matching_groups(tmp_path):
    path = tmp_path / "subset"
    root = tmp_path / "issue"
    custody = grade.Custody("a" * 64, panel_issue.grouping(_groups()))
    pin = panel_once.preregister(path, custody=custody, target_sha=grade.target_digest(_private(), custody))
    issue = panel_issue.load(root, synthetic(root))
    with pytest.raises(ValueError, match="size"):
        _replay(path, pin, issue)
    assert _sha(path.read_bytes()) == pin


def test_relocation_fresh_state_and_hardlink_are_refused(panel, tmp_path):
    original = tmp_path / "origin"
    other = tmp_path / "other"
    pin = panel_once.preregister(original, **panel.registration)
    plan = original.read_bytes()
    with pytest.raises(FileNotFoundError):
        _replay(other, pin, panel.issue)
    assert not other.exists()
    other.symlink_to(original)
    with pytest.raises(ValueError, match="symlinks"):
        _replay(other, pin, panel.issue)
    other.unlink()
    other.hardlink_to(original)
    with pytest.raises(ValueError, match="identity"):
        _replay(original, pin, panel.issue)
    other.unlink()
    original.rename(other)
    with pytest.raises(ValueError, match="identity"):
        _replay(other, pin, panel.issue)
    original.write_bytes(plan)
    original.chmod(0o600)
    with pytest.raises(ValueError, match="identity"):
        _replay(original, pin, panel.issue)
    original.unlink()
    new = panel_once.preregister(original, **panel.registration)
    assert pin != new
    with pytest.raises(ValueError, match="external plan"):
        _replay(original, pin, panel.issue)


@pytest.mark.parametrize("problem", ["private_exception", "commitment"])
def test_private_failure_consumes_read_without_returning_private_details(panel, tmp_path, problem):
    path = tmp_path / "failed"
    pin = panel_once.preregister(path, **panel.registration)

    def fail():
        if problem == "private_exception":
            raise RuntimeError(panel.rows.target[0])
        return panel.rows._replace(target=panel.rows.target[::-1])

    with pytest.raises(panel_once.Spent, match="Private grade") as error:
        _replay(path, pin, panel.issue, fail)
    assert error.value.__context__ is None and panel.rows.target[0] not in str(error.value)
    state = path.read_bytes()
    assert len(state.splitlines()) == 2
    assert panel.rows.target[0].encode() not in state
    for issue in (panel.issue, panel.changed):
        with pytest.raises(panel_once.Spent):
            _replay(path, pin, issue)
    assert path.read_bytes() == state


def test_interrupted_process_and_torn_tail_never_reopen_the_panel(panel, tmp_path):
    path = tmp_path / "interrupted"
    pin = panel_once.preregister(path, **panel.registration)
    code = """
import os, sys
from scripts.discovery import panel_once, panel_issue
root, ledger, plan_sha, issue_sha = sys.argv[1:]
issue = panel_issue.load(root, issue_sha)
panel_once.grade_once(ledger, plan_sha=plan_sha, issue=issue, issue_sha=issue_sha,
                      read_private=lambda: os._exit(73))
"""
    child = subprocess.run(
        [sys.executable, "-c", code, panel.root, path, pin, panel.issue.sha], check=False, timeout=12
    )
    assert child.returncode == 73
    state = path.read_bytes()
    assert len(state.splitlines()) == 2
    with pytest.raises(panel_once.Spent, match="committed"):
        _replay(path, pin, panel.issue)
    with pytest.raises(panel_once.Spent, match="Different"):
        _replay(path, pin, panel.changed)
    for damaged in (state[:-4], state + b'{"partial":1}\n', state.partition(b"\n")[0] + b"\n"):
        path.chmod(0o600)
        path.write_bytes(damaged)
        path.chmod(0o400)
        with pytest.raises(panel_once.Spent):
            _replay(path, pin, panel.issue)


def test_fsync_failure_before_read_and_crash_after_complete_commit(panel, tmp_path, monkeypatch):
    path = tmp_path / "reservation"
    pin = panel_once.preregister(path, **panel.registration)

    def error(_):
        raise OSError("injected reservation fsync failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", error)
        with pytest.raises(OSError, match="injected"):
            _replay(path, pin, panel.issue)
    with pytest.raises(panel_once.Spent):
        _replay(path, pin, panel.issue)

    path = tmp_path / "committed"
    pin = panel_once.preregister(path, **panel.registration)

    def interrupt(*_):
        raise InterruptedError("after commit")

    with monkeypatch.context() as patch:
        patch.setattr(panel_once, "_checked_aggregate", interrupt)
        with pytest.raises(InterruptedError):
            _replay(path, pin, panel.issue, lambda: panel.rows)
    body = _replay(path, pin, panel.issue)
    assert json.loads(body)["all"]["owners"] == grade.OWNERS
    raw = path.read_bytes()
    path.chmod(0o600)
    path.write_bytes(raw.replace(b'"offered":0', b'"offered":1'))
    path.chmod(0o400)
    assert raw != path.read_bytes()
    with pytest.raises(panel_once.Spent, match="committed"):
        _replay(path, pin, panel.issue)
