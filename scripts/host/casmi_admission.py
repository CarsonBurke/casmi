from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

STARVE_S = 20 * 60
USER_CGROUP = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")

MAX_WORKERS = 4
APPROVAL = "CASMI_LEAD_APPROVED"
POOL_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "NUMBA_NUM_THREADS",
             "RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "TORCHINDUCTOR_COMPILE_THREADS", "TF_NUM_INTRAOP_THREADS",
             "GOMAXPROCS", "PYTHON_CPU_COUNT")


MLQ_DEFAULT_CAP = 24 * 2 ** 30


def own_cap(cgroup: Path | None = None) -> int | None:
    try:
        if cgroup is None:
            rel = Path("/proc/self/cgroup").read_text().split("0::", 1)[1].strip().lstrip("/")
            cgroup = Path("/sys/fs/cgroup") / rel
        text = (cgroup / "memory.max").read_text().strip()
        return None if text == "max" else int(text)
    except (OSError, IndexError, ValueError):
        return None


def undeclared(declared_mib: float, cap: int | None) -> str | None:
    if cap is None or (cap == MLQ_DEFAULT_CAP and declared_mib * 2 ** 20 < cap):
        return (f"the job declares {declared_mib:.0f}M, but mlq caps it at "
                f"{'nothing' if cap is None else f'{cap / 2 ** 30:.1f}G'}: it was queued without mlq's --memory, so "
                f"mlqd charges it its 24G default. Pass --memory to mlq submit (snap_submit and cpujob do)")
    return None

def over_limit(flag: str, n: float, approved: str | None) -> str | None:
    if n <= MAX_WORKERS or approved:
        return None
    return (f"{flag} {n:g} is more than {MAX_WORKERS}, the host's worker limit: run {MAX_WORKERS} or fewer (the "
            f"declared memory covers all workers together), or pass --lead-approved REASON with the lead's explicit "
            f"OK, given for a quiet host")


def clamp_cpus(environ: dict[str, str], getaffinity=os.sched_getaffinity,
               setaffinity=os.sched_setaffinity) -> str | None:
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
    try:
        current = int((cgroup / "memory.current").read_text())
        stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
        return (current - int(stat["file"]) + int(stat["shmem"])) / 2**30
    except (OSError, ValueError, KeyError):
        return None


def gpu_memory(timeout: float = 10.0) -> tuple[float, float, dict[str, float]] | None:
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
