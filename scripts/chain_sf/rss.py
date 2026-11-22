"""Run a command, forward SIGTERM/SIGINT to it, and append its wall time, CPU and peak memory to a JSON-lines file.

    rss.py LABEL OUT.jsonl -- CMD...

The totals are the command's cgroup's (`casmi.usage.Scope`), so they count every process it starts, pool workers
included. A command that begins with `systemd-run --scope` or `scripts/host/gpuscope` (the memory cap) runs in the transient scope it makes for
itself: that scope is watched from the moment the command moves into it, and its last sample stands once it has
gone (up to `INTERVAL` seconds stale). Any other command shares this wrapper's cgroup (under mlq without
`systemd-run`, mlqd's: `dedicated` false, the totals are other jobs' too). `largest_waited_rss_gb` is the largest
peak RSS of a single process this wrapper or its waited-for descendants reaped (`RUSAGE_CHILDREN`): the command's
own process, not a forkserver pool's workers. Recorded on time-limit kills too (mlq sends SIGTERM).

Under `scripts/host/gpuscope` the command first waits for GPU admission in this cgroup, for as long as it takes, so
the scope is awaited without a deadline and the wait is recorded apart (`wait_s`; `wall_s` includes it). The scope's
VRAM (nvidia-smi's per-process memory, summed over its processes, sampled every `VRAM_INTERVAL` seconds) is recorded
as `vram_peak_gib`, and both peaks are printed against gpuscope's `--mem` and `--vram` declarations (`declared`).
"""
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from casmi.usage import Scope, cgroup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))
import casmi_admission  # noqa: E402

INTERVAL = 0.5
VRAM_INTERVAL = 2.0
GIB_PER = {"K": 2**-20, "M": 2**-10, "G": 1, "T": 2**10}
MOVE_WAIT_S = 30.0  # how long systemd-run may take to move the command into its scope (gpuscope: no limit)


def moved(child: subprocess.Popen, cmd: list[str]) -> Path | None:
    """The scope `systemd-run --scope` moved the command into, or None if it is not such a command or did not leave
    this cgroup in time (then this cgroup is measured)."""
    mine = cgroup()
    gpuscope = os.path.basename(cmd[0]) == "gpuscope"
    scoped = gpuscope or (os.path.basename(cmd[0]) == "systemd-run" and "--scope" in cmd)
    if not scoped or mine is None:
        return None
    t0 = time.monotonic()
    while child.poll() is None and (gpuscope or time.monotonic() < t0 + MOVE_WAIT_S):
        path = cgroup(child.pid)
        if path is not None and path != mine:
            wanted = next((a.split("=", 1)[1] for a in cmd if a.startswith("--slice=")), None)
            if os.path.basename(cmd[0]) == "gpuscope":
                wanted = "mlq-jobs.slice"
            if wanted and wanted not in path.parts:
                print(f"[rss] WARNING: asked for {wanted} but the scope runs in {path}: its memory cap does not apply",
                      flush=True)
            return path
        time.sleep(0.01 if time.monotonic() < t0 + MOVE_WAIT_S else 0.1)
    if child.poll() is not None:
        return None
    print(f"[rss] the command did not leave this cgroup within {MOVE_WAIT_S:.0f} s: measuring this one", flush=True)
    return None


def declared(cmd: list[str]) -> dict:
    """gpuscope's `--mem` and `--vram` declarations in GiB, if the command is gpuscope's."""
    if os.path.basename(cmd[0]) != "gpuscope" or "--" not in cmd:
        return {}
    opts = [part for a in cmd[1:cmd.index("--")] for part in (a.split("=", 1) if a.startswith("--") else [a])]
    out = {}
    for flag, bare in (("--mem", 2**-30), ("--vram", 1.0)):  # a unitless --mem is bytes (systemd), --vram GiB
        value = next((b for a, b in zip(opts, opts[1:]) if a == flag), "")
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", value.upper()):
            out[f"{flag[2:]}_gib"] = round(float(m[1]) * (GIB_PER[m[2]] if m[2] else bare), 2)
    return out


def watch_vram(path: Path, stop: threading.Event, peak: list, high: list) -> None:
    """Until `stop`: the largest sum of nvidia-smi's per-process memory over the processes in cgroup `path` into
    `peak[0]`, and the cgroup's memory.events `high` count (times it was throttled at MemoryHigh) into `high[0]`."""
    key = "/" + str(path.relative_to("/sys/fs/cgroup"))
    while True:
        card = casmi_admission.gpu_memory()
        if card is not None:
            peak[0] = max(peak[0], card[2].get(key, 0.0))
        try:
            events = dict(line.split() for line in (path / "memory.events").read_text().splitlines())
            high[0] = max(high[0], int(events["high"]))
        except (OSError, ValueError, KeyError):
            pass
        if stop.wait(VRAM_INTERVAL):
            return


label, out = sys.argv[1], sys.argv[2]
cmd = sys.argv[sys.argv.index("--") + 1:]
start = time.time()
own = Scope(INTERVAL)  # started before the command, in case it never leaves this cgroup
child = subprocess.Popen(cmd)
for s in (signal.SIGTERM, signal.SIGINT):
    signal.signal(s, lambda n, _f: child.send_signal(n))
scope, wait, vram, high, stop = own, None, [0.0], [0], threading.Event()
if (path := moved(child, cmd)) is not None:
    own.stop()
    scope = Scope(INTERVAL, path=path, whole=True)
    wait = time.time() - start
    threading.Thread(target=watch_vram, args=(path, stop, vram, high), daemon=True).start()
code = child.wait()
stop.set()
scope.stop()
report = scope.report()
claim = declared(cmd)
waited = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20  # KiB -> GiB
with open(out, "a") as f:
    f.write(json.dumps({"label": label, "exit": code, "wall_s": round(time.time() - start, 1),
                        "largest_waited_rss_gb": round(waited, 2), "scope": report,
                        "wait_s": None if wait is None else round(wait, 1),
                        "vram_peak_gib": None if path is None else round(vram[0], 2),
                        "memory_high_events": None if path is None else high[0], "declared": claim or None,
                        "ended": time.strftime("%F %T")}) + "\n")
summary = "no cgroup accounting" if report is None else (
    f"CPU {report['cpu_s']:.0f} s, anon peak {report['anon_peak_gb']:.1f} GiB, memory.peak "
    f"{report['memory_peak_gb'] or 0:.1f} GiB (page cache included){'' if report['dedicated'] else ', SHARED cgroup'}")
if path is not None:
    summary += f", VRAM peak {vram[0]:.1f} GiB"
if claim.get("mem_gib") and report is not None:
    summary += (f"; declared {claim['mem_gib']:g} GiB host (anon peak {report['anon_peak_gb'] / claim['mem_gib']:.0%} "
                f"of it)")
if claim.get("vram_gib"):
    summary += f", {claim['vram_gib']:g} GiB VRAM (peak {vram[0] / claim['vram_gib']:.0%} of it)"
if claim.get("vram_gib") and vram[0] > claim["vram_gib"]:
    # gpuscope admits other jobs against the declaration, so a peak above it eats their room: their OOM, not ours
    summary += (f"; WARNING: VRAM peak {vram[0]:.1f} GiB exceeds the {claim['vram_gib']:g} declared, which gpuscope "
                f"admits others against: declare --vram {math.ceil(1.1 * vram[0])} next time")
if path is not None and high[0]:
    # memory.events `high` counts every reclaim at MemoryHigh, page cache included: a job reading mmapped stores
    # logs many at no cost. It is a throttle only when the job's own memory (anon) nears MemoryHigh, which gpuscope
    # sets 5% (at least 128 MiB) below the cap.
    cap = claim.get("mem_gib")
    near = report is not None and cap and report["anon_peak_gb"] >= 0.9 * (cap - max(0.125, 0.05 * cap))
    summary += (f"; WARNING: throttled at MemoryHigh {high[0]} times with anon near it (the job slowed, it did not "
                f"fail): declare --memory-max higher, or shrink its memory" if near else
                f"; page cache reclaimed at MemoryHigh {high[0]} times (anon well below it, so no throttle: "
                f"don't raise the cap for this)")
if wait is not None and wait > 10:
    summary += f"; {wait:.0f} s of the wall waiting for admission"
print(f"[rss] {label}: exit {code}, {time.time() - start:.0f} s, {summary}; largest waited process {waited:.1f} GiB",
      flush=True)
sys.exit(code if code >= 0 else 128 - code)
