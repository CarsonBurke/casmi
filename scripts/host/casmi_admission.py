"""The admission ledger `scripts/host/cpujob` (CPU jobs) and `scripts/host/gpuscope` (GPU jobs) share, and the
cgroup and card readings their rules use. Stdlib only: both run under `python3 -I`, so they import this with an
explicit `sys.path` entry for this directory.

A ledger is one JSON file, `{"next": n, "running": {ticket: job}, "waiting": {ticket: job}}`, read and rewritten
under an exclusive flock. Tickets are zero-padded counters, so the smallest waiting ticket is the oldest waiter.
Admission is oldest first with bounded backfill and a small-job lane (`may_start`); the caller says what fits.
Every job carries the pid that holds its place; an entry whose pid is gone is dropped on the next read, so a killed
job releases its share without cleanup (a job that `exec`s keeps its pid, and so its entry, through the exec). A job
whose processes run in a cgroup of their own names it ("cgroup") and holds its place while that cgroup does. The
file format is the one cpujob has used since 2026-11-21, so processes running older copies share it safely: callers
may add fields to a job (cpujob adds "unit", "cgroup", "rule" and "peak"; `admit` adds "pool" and "started"), and
every reader keeps fields it does not know and treats a missing one as its older meaning.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path

# 20 min: long enough to fill threads and memory a big head leaves idle for most of its wait (a typical gap before
# room for it opens is one short job's run, a few minutes), short against the hour-long jobs it waits behind. Its
# worst delay is the bound plus the longest job started by backfill.
STARVE_S = 20 * 60
LANE = "lane"
USER_CGROUP = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")
# The native thread pools a job's declared threads size. casmi_threads.pth sets the same list from CASMI_THREADS.
POOL_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS", "NUMBA_NUM_THREADS",
             "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS")


def thread_env(env: Mapping[str, str], threads: int) -> dict[str, str]:
    """`env` with CASMI_THREADS and the native pools set to a job's declared `threads`. The venv's casmi_threads.pth
    sizes the pools from CASMI_THREADS, but other interpreters (`uv run --with` overlays, system python) skip it and
    start one thread per core. A caller's smaller value (e.g. 1 per worker) is kept; a larger one is capped."""
    env = {**env, "CASMI_THREADS": str(threads)}
    for var in POOL_VARS:
        given = env.get(var, "")
        env[var] = given if given.isdigit() and 0 < int(given) <= threads else str(threads)
    return env


def runtime_dir() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def populated(cgroup: str) -> bool:
    """Whether a cgroup (an absolute path under /sys/fs/cgroup) still holds a process."""
    try:
        return "populated 1" in (Path(cgroup) / "cgroup.events").read_text().splitlines()
    except FileNotFoundError:  # removed: its last process has gone
        return False
    except OSError:  # unreadable is not gone: hold
        return True


def held(job: dict) -> bool:
    """Whether a job still holds its place: its pid lives, or, for a job whose processes run in a cgroup of their
    own ("cgroup", cpujob's scope), that cgroup still holds one, or the job's own process ("child") lives. These
    keep the share of a job whose cpujob was killed outright (SIGKILL, no cleanup) for as long as the job runs on,
    "child" covering the moment before systemd has moved it into its scope."""
    return (alive(job["pid"]) or ("child" in job and alive(job["child"]))
            or ("cgroup" in job and populated(job["cgroup"])))


class Ledger:
    """Running jobs and waiters (FIFO by ticket), in `run`/ledger.json under an exclusive lock on `run`/ledger.lock.
    `with ledger as state:` holds the lock, drops the entries no longer `held`, and writes `state` back on exit."""

    def __init__(self, run: Path) -> None:
        run.mkdir(mode=0o700, exist_ok=True)
        self.path = run / "ledger.json"
        self.lock = open(run / "ledger.lock", "a")

    def __enter__(self) -> dict:
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        try:
            state = json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            state = {"next": 0, "running": {}, "waiting": {}}
        for k in ("running", "waiting"):
            state[k] = {t: j for t, j in state[k].items() if held(j)}
        self.state = state
        return state

    def __exit__(self, *exc) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(self.path)
        fcntl.flock(self.lock, fcntl.LOCK_UN)


def may_start(state: dict, ticket: str, place: Callable[[dict], str | None], now: float,
              starve_s: float = STARVE_S) -> str | None:
    """The pool waiter `ticket` starts in now, or None. `place(job)` is the pool a job would fit in now (None if it
    fits nowhere). The oldest waiter starts as soon as it fits. A younger one backfills (starts when it fits) only
    while the oldest does not fit and has waited under `starve_s`; past that, nothing overtakes it. A job that fits
    in `LANE`, a reserve no other pool uses, starts at once whatever is waiting: it can't delay anyone."""
    job = state["waiting"][ticket]
    pool = place(job)
    if pool is None or pool == LANE:
        return pool
    older = [t for t in state["waiting"] if t < ticket]
    if not older:
        return pool
    head = state["waiting"][min(older)]
    if now - head.get("since", now) >= starve_s or place(head) is not None:
        return None
    return pool


def admit(ledger: Ledger, job: dict, assess: Callable[[dict, str], tuple[Callable[[dict], str | None], object]],
          waiting: Callable[[object, float], None], poll: float = 3.0, starve_s: float = STARVE_S) -> str:
    """Queue `job` (which carries "since", its wall-clock enqueue time) and block until `may_start` admits it;
    returns its ticket, now in `running` with the pool it started in under "pool" and the wall-clock time it started
    under "started". `assess(state, ticket)` runs
    under the lock and returns (place, detail): `place` as `may_start` takes it, and detail for `waiting(detail,
    seconds waited)`, which runs outside the lock after each check that does not admit the job."""
    with ledger as s:
        ticket = f"{s['next']:09d}"
        s["next"] += 1
        s["waiting"][ticket] = job
    t0 = time.monotonic()
    while True:
        with ledger as s:
            s["waiting"].setdefault(ticket, job)
            place, detail = assess(s, ticket)
            if (pool := may_start(s, ticket, place, time.time(), starve_s)) is not None:
                s["running"][ticket] = {**s["waiting"].pop(ticket), "pool": pool, "started": time.time()}
                return ticket
        waiting(detail, time.monotonic() - t0)
        time.sleep(poll)


def release(ledger: Ledger, ticket: str) -> None:
    with ledger as s:
        s["running"].pop(ticket, None)
        s["waiting"].pop(ticket, None)


def resident_gib(cgroup: Path) -> float | None:
    """A cgroup's memory that reclaim cannot take back without swap, in GiB: memory.current less its reclaimable
    page cache (file pages other than shmem), so anon, shmem and kernel memory. None if the cgroup is gone."""
    try:
        current = int((cgroup / "memory.current").read_text())
        stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
        return (current - int(stat["file"]) + int(stat["shmem"])) / 2**30
    except (OSError, ValueError, KeyError):
        return None


def gpu_memory(timeout: float = 10.0) -> tuple[float, float, dict[str, float]] | None:
    """The card's used and total memory and each compute process's use summed by its cgroup (path relative to the
    cgroup root, as in /proc/PID/cgroup), all GiB as nvidia-smi reports them (CUDA context and allocator reserve
    included). One GPU. None if nvidia-smi fails."""
    def query(*args: str) -> list[list[str]]:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=timeout, check=True).stdout
        return [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]

    try:
        used, total = map(float, query("--query-gpu=memory.used,memory.total")[0])
        apps = query("--query-compute-apps=pid,used_memory")
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    by: dict[str, float] = {}
    for pid, mib in apps:
        try:
            cgroup = Path(f"/proc/{pid}/cgroup").read_text().split("0::", 1)[1].strip()
            by[cgroup] = by.get(cgroup, 0.0) + float(mib) / 1024
        except (OSError, IndexError, ValueError):
            continue
    return used / 1024, total / 1024, by
