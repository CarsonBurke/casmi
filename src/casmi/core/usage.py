"""What a job used: CPU seconds and peak memory, counted so that pool workers are not missed.

`resource.getrusage(RUSAGE_CHILDREN)` counts only children this process has waited for. A forkserver pool's
workers are the forkserver's children, not ours, so it reads 0 for them; for a fork pool it is the largest single
child, never a sum. Two readings replace it:

- `Scope`: the totals of the job's cgroup. An mlq job runs under `systemd-run --user --scope`, whose cgroup holds
  every descendant (forkserver workers included): CPU from `cpu.stat`, peak memory from `memory.peak`. That peak
  includes page cache (a memory-mapped store read once counts), so `Scope` also samples `memory.stat` and reports
  the peak of anonymous memory (what an OOM kill is about) apart from file pages. `dedicated` says whether the
  cgroup held this job alone (outside `systemd-run --scope` it is the shell's or session's, or mlqd's, shared).
  `Scope(path=...)` watches another cgroup: `scripts/chain_sf/rss.py` watches the scope its command's
  `systemd-run --scope` makes.
- `process()`: this process's own CPU seconds (`RUSAGE_SELF`) and peak RSS (`VmHWM`, reset by `execve`). Called inside a worker at the end of a
  task and returned with the task's result, it gives each worker's totals so far; `Workers` keeps the last reading
  per worker and sums them.

    with Scope() as scope:
        ...  # pool.imap(task, ...): each result carries `process()`; `workers.add(result.usage)`
    report = {"scope": scope.report(), "main": process(), "workers": workers.report()}
"""

from __future__ import annotations

import os
import resource
import threading
import time
from pathlib import Path

GIB = 2**30


def _peak_rss_bytes(used: resource.struct_rusage) -> int:
    """This process's peak resident set: the kernel's `VmHWM`, which `execve` resets. `ru_maxrss` survives
    `execve`, so a subprocess or spawn child of a large parent would read the parent's peak as its own; it is the
    fallback only where /proc is missing."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return used.ru_maxrss * 1024


def process() -> dict:
    """This process's id, CPU seconds (user + system) so far and peak RSS (GiB)."""
    used = resource.getrusage(resource.RUSAGE_SELF)
    return {"pid": os.getpid(), "cpu_s": used.ru_utime + used.ru_stime, "peak_rss_gb": _peak_rss_bytes(used) / GIB}


class Workers:
    """Readings of `process()` taken in pool workers: the last per worker is its total, so the sum over workers
    is the pool's CPU (as of each worker's last task) and the largest peak its largest worker. A reading taken
    before the task's result is pickled misses what pickling it costs. Under a fork pool (not forkserver) a worker's
    peak RSS starts at the parent's resident size (its pages are shared copy-on-write), so it is not the worker's own
    memory there."""

    def __init__(self):
        self.last: dict[int, dict] = {}

    def add(self, reading: dict) -> None:
        self.last[reading["pid"]] = reading

    def report(self) -> dict:
        readings = self.last.values()
        return {"workers": len(self.last), "cpu_s": sum(r["cpu_s"] for r in readings),
                "largest_peak_rss_gb": max((r["peak_rss_gb"] for r in readings), default=0.0)}


def cgroup(pid: int | str = "self") -> Path | None:
    """A process's (by default this one's) cgroup (v2) directory; None where there is none to read (no cgroup v2,
    or no CPU or memory accounting enabled for it)."""
    try:
        line = next(x for x in Path(f"/proc/{pid}/cgroup").read_text().splitlines() if x.startswith("0::"))
    except (OSError, StopIteration):
        return None
    path = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    return path if (path / "cpu.stat").exists() and (path / "memory.stat").exists() else None


def _ancestry(pid: int) -> list[int]:
    """`pid` and its ancestors."""
    out = []
    while pid > 1:
        out.append(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return out


def _nested(path: Path) -> bool:
    """Whether the cgroup has child cgroups: their processes count in its totals but are not in its `cgroup.procs`."""
    return _stat(path / "cgroup.stat").get("nr_descendants", 0) > 0


def dedicated(path: Path) -> bool:
    """Whether every process in the cgroup, and in no child cgroup, is this process, one of its ancestors or one of
    its descendants (one that exited while being looked at is not counted against it). Asked once, when a job's
    reading starts: a process joins a cgroup by being forked there, so later ones are the job's own (an orphan of
    the job, reparented out of its ancestry in teardown, still is). An mlq attempt's scope (mlqd makes one per
    attempt, `mlq-<job>-<attempt>-<token>.scope`) is this job's whole, a sibling like the `| tee` of its log included."""
    if _nested(path):
        return False
    job = os.environ.get("MLQ_JOB_ID")
    if job and path.name.startswith(f"mlq-{job}-") and path.name.endswith(".scope"):
        return True
    me, above = os.getpid(), set(_ancestry(os.getpid()))
    for pid in (int(p) for p in (path / "cgroup.procs").read_text().split()):
        if pid not in above and me not in _ancestry(pid) and Path(f"/proc/{pid}").exists():
            return False
    return True


def _stat(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


class Scope:
    """A cgroup's CPU and memory, sampled every `interval` seconds by a thread: CPU since this object was made,
    `memory.peak` (the cgroup's lifetime peak, page cache included), the peak of anonymous memory and the file
    pages at that moment, and whether the cgroup held this job alone (`dedicated`: at the first sample, and no
    child cgroup since). `since` is when
    the CPU and anon readings start (`memory.peak` is the cgroup's lifetime's); `samples` counts the samples taken
    (0: nothing was read, the cgroup was gone first).

    The cgroup is this process's own by default. `path` watches another, from its start (`whole`: CPU and anon
    baselines 0), e.g. the transient scope a child `systemd-run --scope` made for itself; once it has gone (its last
    process exited), `report` gives the last sample's values, up to `interval` seconds stale. On a machine without
    cgroup v2 accounting, `report` is None."""

    def __init__(self, interval: float = 0.5, path: Path | None = None, whole: bool = False):
        self.path, self.interval = path or cgroup(), interval
        self.anon_peak = self.file_at_anon_peak = self.cpu = 0
        self.memory_peak, self.alone, self.samples = None, True, 0
        self.since = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if self.path is not None:
            self.cpu0 = 0 if whole else _stat(self.path / "cpu.stat")["usage_usec"]
            self.anon_start = 0 if whole else _stat(self.path / "memory.stat")["anon"]
            self._sample()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _sample(self) -> None:
        with self._lock:  # `report` samples too, alongside the thread
            self._sample_locked()

    def _sample_locked(self) -> None:
        try:
            stat = _stat(self.path / "memory.stat")
            self.cpu = _stat(self.path / "cpu.stat")["usage_usec"] - self.cpu0
            peak = self.path / "memory.peak"
            self.memory_peak = int(peak.read_text()) if peak.exists() else None
            self.alone = self.alone and (dedicated(self.path) if self.samples == 0 else not _nested(self.path))
        except OSError:  # gone: the last sample stands
            return
        self.samples += 1
        if stat["anon"] > self.anon_peak:
            self.anon_peak, self.file_at_anon_peak = stat["anon"], stat["file"]

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._sample()
            self._thread = None

    def __enter__(self) -> Scope:
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def report(self) -> dict | None:
        if self.path is None:
            return None
        self._sample()
        return {"cgroup": str(self.path), "dedicated": self.alone, "cpu_s": self.cpu / 1e6,
                "memory_peak_gb": None if self.memory_peak is None else self.memory_peak / GIB,
                "anon_start_gb": self.anon_start / GIB, "anon_peak_gb": self.anon_peak / GIB,
                "file_at_anon_peak_gb": self.file_at_anon_peak / GIB,
                "sampled_every_s": self.interval, "samples": self.samples, "since": self.since,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
