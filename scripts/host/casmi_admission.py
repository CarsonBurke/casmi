"""The admission ledger `scripts/host/gpuscope` uses for GPU jobs outside mlq's controlled admission, and the cgroup
and card readings its rule (and `scripts/chain_sf/rss.py`) uses. Stdlib only: gpuscope runs under `python3 -I`, so it
imports this with an explicit `sys.path` entry for this directory. (`scripts/host/cpujob` used one too, until it
became a front for mlq.)

A ledger is one JSON file, `{"next": n, "running": {ticket: job}, "waiting": {ticket: job}}`, read and rewritten
under an exclusive flock. Tickets are zero-padded counters, so the smallest waiting ticket is the oldest waiter.
Admission is oldest first with bounded backfill (`may_start`); the caller says what fits. Every job carries the pid
that holds its place; an entry whose pid is gone is dropped on the next read, so a killed job releases its share
without cleanup (a job that `exec`s keeps its pid, and so its entry, through the exec). Callers may add fields to a
job (`admit` adds "pool" and "started"), and every reader keeps fields it does not know, so processes running older
copies share a ledger safely.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

# 20 min: long enough to fill threads and memory a big head leaves idle for most of its wait (a typical gap before
# room for it opens is one short job's run, a few minutes), short against the hour-long jobs it waits behind. Its
# worst delay is the bound plus the longest job started by backfill.
STARVE_S = 20 * 60
USER_CGROUP = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")

# The host's worker rule (the lead's brief of 2026-11-23, after an omni.serve of 6 workers and an 8-process pool
# thrashed the host together): a job runs 4 workers or fewer, and more only with the lead's explicit OK, on a quiet
# host. cpujob (--threads) and snap_submit (--cpus) refuse more without `--lead-approved REASON`, which reaches the
# job as APPROVAL. Inside the job `clamp_cpus` holds it there whatever mlq granted: a direct `mlq submit --cpus 8`, or
# the grant mlq doubles for a command that waited for its CPUs.
MAX_WORKERS = 4
APPROVAL = "CASMI_LEAD_APPROVED"
# mlq sizes these to the grant (mlqueue resources.rs THREAD_POOL_VARS); a narrowed job sizes them to its CPUs.
POOL_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "NUMBA_NUM_THREADS",
             "RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "TORCHINDUCTOR_COMPILE_THREADS", "TF_NUM_INTRAOP_THREADS",
             "GOMAXPROCS", "PYTHON_CPU_COUNT")



MLQ_DEFAULT_CAP = 24 * 2 ** 30  # mlqd's default_memory_max (~/.config/mlqueue/config.toml): a job given no --memory


def own_cap(cgroup: Path | None = None) -> int | None:
    """This process's cgroup memory.max in bytes (None: no cap, or unreadable)."""
    try:
        if cgroup is None:
            rel = Path("/proc/self/cgroup").read_text().split("0::", 1)[1].strip().lstrip("/")
            cgroup = Path("/sys/fs/cgroup") / rel
        text = (cgroup / "memory.max").read_text().strip()
        return None if text == "max" else int(text)
    except (OSError, IndexError, ValueError):
        return None


def undeclared(declared_mib: float, cap: int | None) -> str | None:
    """Why a job whose command declares `declared_mib` but whose mlq scope is capped at `cap` was queued without
    mlq's --memory (mlqd then caps and charges it 24G, its default, and holds other starts behind that), else None."""
    if cap is None or (cap == MLQ_DEFAULT_CAP and declared_mib * 2 ** 20 < cap):
        return (f"the job declares {declared_mib:.0f}M, but mlq caps it at "
                f"{'nothing' if cap is None else f'{cap / 2 ** 30:.1f}G'}: it was queued without mlq's --memory, so "
                f"mlqd charges it its 24G default. Pass --memory to mlq submit (snap_submit and cpujob do)")
    return None

def over_limit(flag: str, n: float, approved: str | None) -> str | None:
    """Why `flag n` is refused (more than MAX_WORKERS without the lead's approval), else None."""
    if n <= MAX_WORKERS or approved:
        return None
    return (f"{flag} {n:g} is more than {MAX_WORKERS}, the host's worker limit: run {MAX_WORKERS} or fewer (the "
            f"declared memory covers all workers together), or pass --lead-approved REASON with the lead's explicit "
            f"OK, given for a quiet host")


def clamp_cpus(environ: dict[str, str], getaffinity=os.sched_getaffinity,
               setaffinity=os.sched_setaffinity) -> str | None:
    """Without the lead's approval (APPROVAL in `environ`), narrow this process's CPUs, which everything it execs
    inherits, to MAX_WORKERS, and MLQ_CPUS and the pool sizes in `environ` with them. Returns what it narrowed
    ("8 CPUs, grant 8"), else None."""
    if environ.get(APPROVAL):
        return None
    cpus = sorted(getaffinity(0))
    before = f"{len(cpus)} CPUs, grant {environ.get('MLQ_CPUS', 'none')}"
    narrowed = len(cpus) > MAX_WORKERS
    if narrowed:
        setaffinity(0, cpus[:MAX_WORKERS])
    try:
        if float(environ["MLQ_CPUS"]) > MAX_WORKERS:
            environ["MLQ_CPUS"], narrowed = str(MAX_WORKERS), True
    except (KeyError, ValueError):
        pass
    for v in POOL_VARS:
        if environ.get(v, "").isdigit() and int(environ[v]) > MAX_WORKERS:
            environ[v], narrowed = str(MAX_WORKERS), True
    return before if narrowed else None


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


class Ledger:
    """Running jobs and waiters (FIFO by ticket), in `run`/ledger.json under an exclusive lock on `run`/ledger.lock.
    `with ledger as state:` holds the lock, drops entries whose pid is dead, and writes `state` back on exit."""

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
            state[k] = {t: j for t, j in state[k].items() if alive(j["pid"])}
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
    while the oldest does not fit and has waited under `starve_s`; past that, nothing overtakes it."""
    pool = place(state["waiting"][ticket])
    if pool is None:
        return None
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
    under "started". `assess(state, ticket)` runs under the lock and returns (place, detail): `place` as `may_start` takes it, and detail for `waiting(detail,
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


def parse_pmon(text: str) -> dict[int, float]:
    """`nvidia-smi pmon -c 1 -s u` as {pid: SM %}: the share of the last sample period a kernel of that process ran.
    A "-" (no kernel in the period) is 0; a process listed twice (C and G rows) sums."""
    out: dict[int, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4 or line.lstrip().startswith("#"):
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        sm = float(parts[3]) if parts[3].replace(".", "", 1).isdigit() else 0.0
        out[pid] = out.get(pid, 0.0) + sm
    return out


def gpu_sm(timeout: float = 10.0) -> dict[str, float] | None:
    """Each process's SM % (`parse_pmon`) summed by its cgroup (path relative to the cgroup root, as in
    /proc/PID/cgroup), at most 100 per cgroup. The card's busy share by job, where nvidia-smi's utilisation is the
    card's alone. None if nvidia-smi fails."""
    try:
        text = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True, text=True,
                              timeout=timeout, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    by: dict[str, float] = {}
    for pid, sm in parse_pmon(text).items():
        try:
            cgroup = Path(f"/proc/{pid}/cgroup").read_text().split("0::", 1)[1].strip()
        except (OSError, IndexError):
            continue
        by[cgroup] = min(100.0, by.get(cgroup, 0.0) + sm)
    return by
