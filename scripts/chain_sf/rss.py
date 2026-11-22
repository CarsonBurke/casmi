"""Run a command, forward SIGTERM/SIGINT to it, and append its wall time, CPU and peak memory to a JSON-lines file.

    rss.py LABEL OUT.jsonl -- CMD...

The totals are the command's cgroup's (`casmi.usage.Scope`), so they count every process it starts, pool workers
included. A command that begins with `systemd-run --scope` or `scripts/host/gpuscope` (the memory cap) runs in the transient scope it makes for
itself: that scope is watched from the moment the command moves into it, and its last sample stands once it has
gone (up to `INTERVAL` seconds stale). Any other command shares this wrapper's cgroup (under mlq without
`systemd-run`, mlqd's: `dedicated` false, the totals are other jobs' too). `largest_waited_rss_gb` is the largest
peak RSS of a single process this wrapper or its waited-for descendants reaped (`RUSAGE_CHILDREN`): the command's
own process, not a forkserver pool's workers. Recorded on time-limit kills too (mlq sends SIGTERM).
"""
import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

from casmi.usage import Scope, cgroup

INTERVAL = 0.5
MOVE_WAIT_S = 30.0  # how long systemd-run may take to move the command into its scope


def moved(child: subprocess.Popen, cmd: list[str]) -> Path | None:
    """The scope `systemd-run --scope` moved the command into, or None if it is not such a command or did not leave
    this cgroup in time (then this cgroup is measured)."""
    mine = cgroup()
    scoped = os.path.basename(cmd[0]) == "gpuscope" or (os.path.basename(cmd[0]) == "systemd-run" and "--scope" in cmd)
    if not scoped or mine is None:
        return None
    deadline = time.monotonic() + MOVE_WAIT_S
    while child.poll() is None and time.monotonic() < deadline:
        path = cgroup(child.pid)
        if path is not None and path != mine:
            wanted = next((a.split("=", 1)[1] for a in cmd if a.startswith("--slice=")), None)
            if os.path.basename(cmd[0]) == "gpuscope":
                wanted = "mlq-jobs.slice"
            if wanted and wanted not in path.parts:
                print(f"[rss] WARNING: asked for {wanted} but the scope runs in {path}: its memory cap does not apply",
                      flush=True)
            return path
        time.sleep(0.01)
    print(f"[rss] the command did not leave this cgroup within {MOVE_WAIT_S:.0f} s: measuring this one", flush=True)
    return None


label, out = sys.argv[1], sys.argv[2]
cmd = sys.argv[sys.argv.index("--") + 1:]
start = time.time()
own = Scope(INTERVAL)  # started before the command, in case it never leaves this cgroup
child = subprocess.Popen(cmd)
for s in (signal.SIGTERM, signal.SIGINT):
    signal.signal(s, lambda n, _f: child.send_signal(n))
scope = own
if (path := moved(child, cmd)) is not None:
    own.stop()
    scope = Scope(INTERVAL, path=path, whole=True)
code = child.wait()
scope.stop()
report = scope.report()
waited = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20  # KiB -> GiB
with open(out, "a") as f:
    f.write(json.dumps({"label": label, "exit": code, "wall_s": round(time.time() - start, 1),
                        "largest_waited_rss_gb": round(waited, 2), "scope": report,
                        "ended": time.strftime("%F %T")}) + "\n")
summary = "no cgroup accounting" if report is None else (
    f"CPU {report['cpu_s']:.0f} s, anon peak {report['anon_peak_gb']:.1f} GiB, memory.peak "
    f"{report['memory_peak_gb'] or 0:.1f} GiB (page cache included){'' if report['dedicated'] else ', SHARED cgroup'}")
print(f"[rss] {label}: exit {code}, {time.time() - start:.0f} s, {summary}; largest waited process {waited:.1f} GiB",
      flush=True)
sys.exit(code if code >= 0 else 128 - code)
