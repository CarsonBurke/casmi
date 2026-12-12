from __future__ import annotations

import os
import resource
import threading
import time
from pathlib import Path

GIB = 2**30


def _peak_rss_bytes(used: resource.struct_rusage) -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return used.ru_maxrss * 1024


def process() -> dict:
    used = resource.getrusage(resource.RUSAGE_SELF)
    return {"pid": os.getpid(), "cpu_s": used.ru_utime + used.ru_stime, "peak_rss_gb": _peak_rss_bytes(used) / GIB}


class Workers:
    def __init__(self):
        self.last: dict[int, dict] = {}

    def add(self, reading: dict) -> None:
        self.last[reading["pid"]] = reading

    def report(self) -> dict:
        readings = self.last.values()
        return {"workers": len(self.last), "cpu_s": sum(r["cpu_s"] for r in readings),
                "largest_peak_rss_gb": max((r["peak_rss_gb"] for r in readings), default=0.0)}


def cgroup(pid: int | str = "self") -> Path | None:
    try:
        line = next(x for x in Path(f"/proc/{pid}/cgroup").read_text().splitlines() if x.startswith("0::"))
    except (OSError, StopIteration):
        return None
    path = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    return path if (path / "cpu.stat").exists() and (path / "memory.stat").exists() else None


def _ancestry(pid: int) -> list[int]:
    out = []
    while pid > 1:
        out.append(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return out


def _nested(path: Path) -> bool:
    return _stat(path / "cgroup.stat").get("nr_descendants", 0) > 0


def dedicated(path: Path) -> bool:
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
        with self._lock:
            self._sample_locked()

    def _sample_locked(self) -> None:
        try:
            stat = _stat(self.path / "memory.stat")
            self.cpu = _stat(self.path / "cpu.stat")["usage_usec"] - self.cpu0
            peak = self.path / "memory.peak"
            self.memory_peak = int(peak.read_text()) if peak.exists() else None
            self.alone = self.alone and (dedicated(self.path) if self.samples == 0 else not _nested(self.path))
        except OSError:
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
