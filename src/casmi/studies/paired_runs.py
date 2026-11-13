"""Run independent CPU/GPU command tracks inside one exclusive mlq lease.

Submit with --max-parallel-runs 1, a <=15m lease and a MemoryMax=28G scope.
Commands are foreground argv arrays, not shell strings; each track is sequential.
The helper itself does not submit work or allocate machine resources.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

TRACKS = ("cpu", "gpu")
GRACE_SECONDS = 1.0
REAP_SECONDS = 2.0


def read_plan(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    plan = json.loads(raw)
    if not isinstance(plan, dict) or set(plan) - {*TRACKS, "out", "deadline_seconds"}:
        raise ValueError("plan must contain cpu/gpu command lists, out and an optional deadline_seconds")
    deadline = plan.get("deadline_seconds", 840)
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or not 0 < deadline <= 870:
        raise ValueError("deadline_seconds must be positive and at most 870")
    plan["deadline_seconds"] = float(deadline)
    if not isinstance(plan.get("out"), str) or not plan["out"] or "\0" in plan["out"]:
        raise ValueError("out must be a nonempty path string")
    for track in TRACKS:
        commands = plan.setdefault(track, [])
        if not isinstance(commands, list):
            raise ValueError(f"{track} must be a list")
        for command in commands:
            if not isinstance(command, dict) or set(command) - {"name", "argv", "env"}:
                raise ValueError("commands accept name, argv and optional env only")
            if not isinstance(command.get("name"), str) or not command["name"].strip():
                raise ValueError("each command needs a name")
            argv = command.get("argv")
            if (not isinstance(argv, list) or not argv or not argv[0]
                    or any(not isinstance(x, str) or "\0" in x for x in argv)):
                raise ValueError("argv must be a nonempty list of strings, never a shell string")
            env = command.setdefault("env", {})
            if not isinstance(env, dict) or any(
                not isinstance(k, str) or not k or "=" in k or "\0" in k
                or not isinstance(v, str) or "\0" in v for k, v in env.items()
            ):
                raise ValueError("env must map environment names to string values")
    return plan, hashlib.sha256(raw).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def subreaper() -> None:
    """Own orphaned grandchildren too, so cancellation can kill and reap them."""
    if sys.platform != "linux":
        raise RuntimeError("paired_runs requires Linux process groups and /proc")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    if libc.prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def child_pids(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except FileNotFoundError:
        return []


def descendant_groups(root: int) -> set[int]:
    pending, seen, groups = child_pids(root), set(), set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        pending.extend(child_pids(pid))
        try:
            group = os.getpgid(pid)
            if group != os.getpgrp():
                groups.add(group)
        except ProcessLookupError:
            pass
    return groups


def reap(children: list[subprocess.Popen]) -> None:
    leaders = {process.pid for process in children}
    for process in children:
        process.poll()
    for pid in child_pids(os.getpid()):
        if pid not in leaders:
            with suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)


def stop_groups(children: list[subprocess.Popen]) -> set[int]:
    """Terminate groups together, then kill/reap within a bounded shutdown window."""
    started, terminated = time.monotonic(), set()
    while True:
        reap(children)
        groups = descendant_groups(os.getpid())
        if not groups:
            return groups
        elapsed = time.monotonic() - started
        for group in groups:
            sig = signal.SIGKILL if elapsed >= GRACE_SECONDS else signal.SIGTERM
            if sig == signal.SIGKILL or group not in terminated:
                with suppress(ProcessLookupError):
                    os.killpg(group, sig)
                terminated.add(group)
        if elapsed >= GRACE_SECONDS + REAP_SECONDS:
            reap(children)
            return descendant_groups(os.getpid()) & groups
        time.sleep(.02)


@dataclass
class Child:
    process: subprocess.Popen
    record: dict
    started: float
    stdout: BinaryIO
    stderr: BinaryIO


def supervise(path: Path) -> int:
    """Keep descendant ownership until a command, including detached children, ends."""
    subreaper()
    # Caught handlers reset to defaults in the executed command. The supervisor
    # stays alive for cleanup when the outer coordinator terminates every group.
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _number, _frame: None)
    try:
        process = subprocess.Popen(json.loads(path.read_text())["argv"], start_new_session=True)
    except OSError as exc:
        print(f"paired_runs command: {exc}", file=sys.stderr, flush=True)
        return 127
    code = process.wait()
    if stop_groups([process]):
        print("paired_runs command: descendants did not exit", file=sys.stderr, flush=True)
        return 1
    if code < 0:
        sig = -code
        if sig not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(sig, signal.SIG_DFL)
        os.kill(os.getpid(), sig)
        return 128 + sig
    return code


def run(plan: dict, plan_path: Path, digest: str) -> tuple[int, Path]:
    out = Path(plan["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    if status_path.exists():
        raise ValueError("out already contains status.json; choose a fresh output directory")
    subreaper()
    started = time.monotonic()
    deadline = started + plan["deadline_seconds"]
    records = {}
    for track in TRACKS:
        records[track] = []
        for index, command in enumerate(plan[track]):
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", command["name"])[:64]
            stem = f"{track}_{index:03d}_{slug}"
            records[track].append({"name": command["name"], "argv": command["argv"],
                "env_keys": sorted(command["env"]), "state": "pending", "returncode": None,
                "duration_seconds": None, "stdout": stem + ".stdout.log", "stderr": stem + ".stderr.log",
                "status_file": stem + ".json", "command_file": stem + ".command.json"})
    report = {"plan": str(plan_path.resolve()), "plan_sha256": digest, "out": str(out),
              "started_unix": time.time(), "deadline_seconds": plan["deadline_seconds"],
              "state": "running", "tracks": records}
    active, children, indices = {}, [], dict.fromkeys(TRACKS, 0)
    requested_signal, cancellation, error = None, None, None

    def handle_signal(number, _frame):
        nonlocal requested_signal
        if requested_signal is None:
            requested_signal = number

    def reason():
        if requested_signal is not None:
            return {"kind": "signal", "signal": requested_signal}
        if time.monotonic() >= deadline:
            return {"kind": "deadline"}
        return None

    def publish(record=None):
        report["elapsed_seconds"] = time.monotonic() - started
        if record is not None:
            atomic_json(out / record["status_file"], record)
        atomic_json(status_path, report)

    def skip_remaining(track, why):
        for record in records[track][indices[track]:]:
            record.update(state="skipped", reason=why, duration_seconds=0.)
            publish(record)
        indices[track] = len(records[track])

    previous = {sig: signal.signal(sig, handle_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        publish()
        while True:
            cancellation = reason()
            if cancellation is not None:
                break
            for track in TRACKS:
                cancellation = reason()
                if cancellation is not None:
                    break
                index = indices[track]
                if track not in active and index < len(records[track]):
                    command, record = plan[track][index], records[track][index]
                    stdout = (out / record["stdout"]).open("wb")
                    try:
                        stderr = (out / record["stderr"]).open("wb")
                    except OSError:
                        stdout.close()
                        raise
                    launched = time.monotonic()
                    try:
                        command_path = out / record["command_file"]
                        atomic_json(command_path, {"argv": command["argv"]})
                        process = subprocess.Popen([sys.executable, "-m", "casmi.studies.paired_runs",
                                                   "--supervise", str(command_path)], env=os.environ | command["env"],
                                                   stdout=stdout, stderr=stderr, start_new_session=True)
                    except OSError as exc:
                        stdout.close()
                        stderr.close()
                        record.update(state="failed", error=str(exc), duration_seconds=time.monotonic() - launched)
                        publish(record)
                        indices[track] += 1
                        skip_remaining(track, "track_failure")
                        continue
                    record.update(state="running", pid=process.pid, pgid=process.pid,
                                  pid_role="command_supervisor", started_unix=time.time())
                    active[track] = Child(process, record, launched, stdout, stderr)
                    children.append(process)
                    publish(record)
                child = active.get(track)
                if child is None:
                    continue
                code = child.process.poll()
                if code is None:
                    continue
                child.record.update(state="succeeded" if code == 0 else "failed", returncode=code,
                    ended_unix=time.time(), duration_seconds=time.monotonic() - child.started)
                child.stdout.close()
                child.stderr.close()
                publish(child.record)
                del active[track]
                indices[track] += 1
                if code:
                    skip_remaining(track, "track_failure")
            if cancellation is not None or all(indices[t] == len(records[t]) for t in TRACKS):
                break
            time.sleep(.03)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if cancellation is not None or error is not None:
            report.update(state="cancelling", cancellation=cancellation, error=error)
            with suppress(OSError):
                publish()
        leftovers = stop_groups(children)
        cancellation = cancellation or reason()
        for track, child in active.items():
            child.record.update(state="cancelled" if cancellation else "failed", returncode=child.process.poll(),
                ended_unix=time.time(), duration_seconds=time.monotonic() - child.started)
            child.stdout.close()
            child.stderr.close()
            indices[track] += 1
            publish(child.record)
        for track in TRACKS:
            skip_remaining(track, "cancelled" if cancellation else "internal_error")
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    failed = error is not None or bool(leftovers) or any(r["state"] == "failed" for rows in records.values() for r in rows)
    code = (128 + cancellation["signal"] if cancellation["kind"] == "signal" else 124) if cancellation else int(failed)
    report.update(state="cancelled" if cancellation else "failed" if failed else "succeeded", exit_code=code,
                  cancellation=cancellation, error=error, unreaped_groups=sorted(leftovers), ended_unix=time.time())
    publish()
    return code, status_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", type=Path)
    group.add_argument("--supervise", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.supervise is not None:
            raise SystemExit(supervise(args.supervise))
        plan, digest = read_plan(args.plan)
        code, status = run(plan, args.plan, digest)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"paired_runs: {exc}\n")
    print(json.dumps({"exit_code": code, "status": str(status)}), flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
