"""Synthetic harness for a custodian's one-call prospective panel grade.

Keep the digest returned by preregister outside the ledger, before issuance.
The custodian must independently freeze the sole acceptable issue digest, verify
the refit and own the local ledger directory. There is no real authorization here.
Digests and advisory locks cannot prevent direct access, a fresh external plan,
or restoring a consistent earlier snapshot.

On a local POSIX filesystem registration, reservation and the final aggregate
are separate durable writes. An interrupted reservation is terminal. Recovery
can only verify and return a complete committed aggregate, never read again.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Callable
from pathlib import Path

from casmi import metric
from scripts.discovery import panel_grade, panel_issue, panel_opportunity


class Spent(RuntimeError):
    """A reservation cannot be retried, including after an interruption."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pin(value: str) -> str:
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected independent SHA-256")
    return value


def _line(body: dict) -> bytes:
    return (json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _path(path) -> Path:
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError("Use the registered ledger path without symlinks")
    return path


def _plan(path, identity, *, custody, target_sha, nonce):
    if type(custody) is not panel_grade.Custody:
        raise ValueError("Expected independent acquisition custody")
    sources = [
        Path(__file__),
        *(Path(m.__file__) for m in (panel_grade, panel_issue, panel_opportunity, metric)),
    ]
    return _line(
        dict(
            schema="casmi.board.synthetic-panel-once.v1",
            lock=panel_grade.LOCK,
            acquisitions=_pin(custody.acquisitions),
            grouping=_pin(custody.grouping),
            target=_pin(target_sha),
            code={p.name: _sha(p.read_bytes()) for p in sources},
            path=str(path),
            identity=[identity.st_dev, identity.st_ino],
            nonce=_pin(nonce),
            allow_evaluation=False,
            allow_promotion=False,
        )
    )


def _append(fd, data):
    # Write complete canonical frames or leave the ledger spent on any short write.
    if os.write(fd, data) != len(data):
        raise OSError("Short ledger write")
    os.fsync(fd)


def preregister(path, *, custody: panel_grade.Custody, target_sha: str) -> str:
    """Create the ledger once. Keep the returned commitment in independent custody."""
    path = _path(path)
    if type(custody) is not panel_grade.Custody:
        raise ValueError("Expected independent acquisition custody")
    for pin in (*custody, target_sha):
        _pin(pin)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb", buffering=0):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.fchmod(fd, 0o600)
        plan = _plan(path, os.fstat(fd), custody=custody, target_sha=target_sha, nonce=secrets.token_hex(32))
        _append(fd, plan)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return _sha(plan)


def _verify_plan(path, identity, plan, plan_sha):
    if _sha(plan) != plan_sha:
        raise ValueError("Ledger disagrees with external plan")
    body = json.loads(plan)
    custody = panel_grade.Custody(body["acquisitions"], body["grouping"])
    target_sha = body["target"]
    expected = _plan(path, identity, custody=custody, target_sha=target_sha, nonce=body["nonce"])
    if plan != expected or identity.st_nlink != 1:
        raise ValueError("Ledger identity, path or grader changed")
    return custody, target_sha


def _checked_aggregate(raw, prefix, issue_sha, target_sha):
    if not raw.startswith(prefix):
        raise Spent("Different issue or incomplete reservation")
    body, separator, proof = raw[len(prefix) :].partition(b"\n")
    body += separator
    if not separator or proof != (_sha(prefix + body) + "\n").encode():
        raise Spent("No intact committed grade")
    report = json.loads(body)
    if (
        body != _line(report)
        or report["schema"] != "casmi.board.paired-grade.v1"
        or report["plan_sha256"] != panel_grade.LOCK
        or report["issue_sha256"] != issue_sha
        or report["target_sha256"] != target_sha
        or report["allow_evaluation"] is not False
        or report["allow_promotion"] is not False
    ):
        raise Spent("Grade binding changed")
    return body


def _evaluate(issue, issue_sha, custody, target_sha, read_private):
    try:
        report = panel_grade.grade(
            issue,
            read_private(),
            custody=custody,
            issue_sha=issue_sha,
            target_sha=target_sha,
        )
        return _line(report)
    except Exception:
        # Do not forward private callback errors or any private rows to the caller.
        pass
    raise Spent("Private grade failed after reservation")


def grade_once(
    path,
    *,
    plan_sha: str,
    issue: panel_issue.Issue,
    issue_sha: str,
    read_private: Callable[[], panel_grade.Targets],
) -> bytes:
    """Return canonical aggregate JSON. Concurrent callers get BlockingIOError.

    Supply the external plan and issue pins on every call. The callback is
    invoked only after the first durable reservation. Identical replays still
    validate the issue, and never invoke the callback.
    """
    _pin(plan_sha)
    _pin(issue_sha)
    path = _path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as ledger:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = os.fstat(fd)
        if not stat.S_ISREG(identity.st_mode):
            raise ValueError("Invalid ledger file")
        plan = ledger.readline()
        custody, target_sha = _verify_plan(path, identity, plan, plan_sha)
        reservation = _line(dict(plan=plan_sha, issue=issue_sha))
        prefix = plan + reservation
        rest = ledger.read()
        mode = stat.S_IMODE(identity.st_mode)
        if rest and (mode != 0o400 or not rest.startswith(reservation)):
            raise Spent("Different issue or incomplete reservation")
        panel_issue.validate(issue, issue_sha)
        lineage = json.loads(issue.lineage)
        if (
            len(issue.owner) != panel_grade.OWNERS
            or len(issue.scans) != panel_grade.SCANS
            or custody != panel_grade.Custody(lineage["acquisitions"], lineage["grouping"])
        ):
            raise ValueError("Wrong panel size or acquisition custody")
        if rest:
            aggregate = _checked_aggregate(plan + rest, prefix, issue_sha, target_sha)
            os.fsync(fd)
            return aggregate
        if mode != 0o600:
            raise Spent("Registration is no longer writable")
        if not callable(read_private):
            raise ValueError("Missing private callback")
        writer = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(writer, "ab", buffering=0):
            if not os.path.samestat(os.fstat(writer), identity):
                raise ValueError("Changed ledger under lock")
            # Only this already-open writer needs to append after reservation.
            os.fchmod(writer, 0o400)
            _append(writer, reservation)
            body = _evaluate(issue, issue_sha, custody, target_sha, read_private)
            _append(writer, body + (_sha(prefix + body) + "\n").encode())
        ledger.seek(0)
        return _checked_aggregate(ledger.read(), prefix, issue_sha, target_sha)
