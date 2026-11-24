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
Under mlq's controlled admission gpuscope runs the command in place, in the attempt's own scope, so that scope is the
one watched (VRAM included; until 2026-11-23 none was, and every such job read "VRAM peak 0% of it").

`memory_full_s` is the time every process of the scope stalled on memory together (memory.pressure `full` total),
and its share of the wall is printed. It is the cost of a cap the job's working set (anon plus the file pages it
rereads) does not fit in: 24146 (omni w1support, 2026-11-23) held anon at 46% of its 8G and reclaimed page cache at
MemoryHigh 1.67M times, stalled at memory full ~23%, and was told the reclaims cost nothing.

`gpu_busy_share` is the mean, over the VRAM samples, of the scope's processes' SM % (nvidia-smi pmon: the share of
each sample period a kernel of theirs ran): how much of its GPU lease the job used the card. Under BUSY_FLOOR, or with
VRAM declared over OVER_DECLARED times the peak, the summary warns (`lease_warnings`).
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
BUSY_FLOOR = 0.20  # of a GPU lease the card ran this job's kernels: below it the lease mostly holds the card idle
OVER_DECLARED = 2.0  # declared VRAM over the peak: above it, the declaration keeps other jobs off the card for nothing
STALL_SHARE = 0.05  # of the wall stalled on memory: above it, the cap costs the job real time
MOVE_WAIT_S = 30.0  # how long systemd-run may take to move the command into its scope (gpuscope: no limit)


def moved(child: subprocess.Popen, cmd: list[str]) -> Path | None:
    """The scope `systemd-run --scope` moved the command into, or None if it is not such a command or did not leave
    this cgroup in time (then this cgroup is measured)."""
    mine = cgroup()
    gpuscope = os.path.basename(cmd[0]) == "gpuscope"
    scoped = gpuscope or (os.path.basename(cmd[0]) == "systemd-run" and "--scope" in cmd)
    if not scoped or mine is None or (gpuscope and os.environ.get("MLQ_ADMISSION") == "controlled"):
        return None  # under controlled admission gpuscope execs the command here, in the attempt's own scope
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


GPUSCOPE_ENV = {"--mem": "CASMI_GPUSCOPE_MEM", "--vram": "CASMI_GPUSCOPE_VRAM"}  # gpuscope's DECLARE_ENV


def declared(cmd: list[str], environ=os.environ) -> dict:
    """gpuscope's `--mem` and `--vram` declarations in GiB, if the command is gpuscope's: its flags, else the
    environment's (snap_submit's way, which keeps them out of mlq's history key)."""
    if os.path.basename(cmd[0]) != "gpuscope" or "--" not in cmd:
        return {}
    opts = [part for a in cmd[1:cmd.index("--")] for part in (a.split("=", 1) if a.startswith("--") else [a])]
    out = {}
    for flag, bare in (("--mem", 2**-30), ("--vram", 1.0)):  # a unitless --mem is bytes (systemd), --vram GiB
        value = next((b for a, b in zip(opts, opts[1:]) if a == flag), environ.get(GPUSCOPE_ENV[flag], ""))
        if m := re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", value.upper()):
            out[f"{flag[2:]}_gib"] = round(float(m[1]) * (GIB_PER[m[2]] if m[2] else bare), 2)
    return out


def full_us(path: Path) -> int | None:
    """The cgroup's memory.pressure `full` total: microseconds all its processes stalled on memory together."""
    try:
        line = next(x for x in (path / "memory.pressure").read_text().splitlines() if x.startswith("full"))
        return int(line.rsplit("total=", 1)[1])
    except (OSError, StopIteration, IndexError, ValueError):
        return None


def high_events(path: Path) -> int | None:
    """The cgroup's memory.events `high`: times it was throttled at MemoryHigh."""
    try:
        return int(dict(line.split() for line in (path / "memory.events").read_text().splitlines())["high"])
    except (OSError, ValueError, KeyError):
        return None


def limit_gib(path: Path, name: str) -> float | None:
    """The cgroup's memory.max or memory.high in GiB, None when unlimited or gone."""
    try:
        text = (path / name).read_text().strip()
        return None if text == "max" else int(text) / 2**30
    except (OSError, ValueError):
        return None


def mine(by: dict[str, float], key: str) -> float:
    """The sum over cgroup `key` and the cgroups under it."""
    return sum(v for k, v in by.items() if k == key or k.startswith(key + "/"))


def watch_vram(path: Path, stop: threading.Event, peak: list, high: list, full: list, busy: list) -> None:
    """Until `stop`: the largest sum of nvidia-smi's per-process memory over the processes in cgroup `path` into
    `peak[0]`, the cgroup's memory.events `high` count (times it was throttled at MemoryHigh) into `high[0]`, its
    memory-full stall since the watch began, in seconds, into `full[0]`, and its processes' SM % (nvidia-smi pmon)
    summed over the samples into `busy[0]`, with the samples counted in `busy[1]`."""
    key = "/" + str(path.relative_to("/sys/fs/cgroup"))
    first, high0 = full_us(path), high_events(path)  # an mlq attempt's scope may have reclaimed before the command
    while True:
        if first is not None and (now := full_us(path)) is not None:
            full[0] = (now - first) / 1e6
        card = casmi_admission.gpu_memory()
        if card is not None:
            peak[0] = max(peak[0], mine(card[2], key))
        if (sm := casmi_admission.gpu_sm()) is not None:
            busy[0] += min(100.0, mine(sm, key))
            busy[1] += 1
        if high0 is not None and (now := high_events(path)) is not None:
            high[0] = max(high[0], now - high0)
        if stop.wait(VRAM_INTERVAL):
            return


def vram_claim(declared_gib: float | None, peak_gib: float | None) -> str:
    """The VRAM declaration against the peak; with no cgroup watched (`peak_gib` None: the command shared this
    wrapper's cgroup with other jobs), a warning that neither the peak nor the busy share was measured, not "0%"
    (24414's summary read "VRAM peak 0% of it" and no busy share for a job its own cgroup was never watched for)."""
    if not declared_gib:
        return ""
    if peak_gib is None:
        return (f", {declared_gib:g} GiB VRAM; WARNING: its VRAM and GPU busy share were not measured (no cgroup of "
                f"its own was watched): `scripts/host/gpulog busy {os.environ.get('MLQ_JOB_ID', 'JOB')}` has its busy "
                f"share")
    return f", {declared_gib:g} GiB VRAM (peak {peak_gib / declared_gib:.0%} of it)"


def lease_warnings(declared_gib: float | None, peak_gib: float, busy_share: float | None) -> str:
    """The loud part of a GPU job's summary: a lease the card spent mostly idle, or a VRAM declaration over
    OVER_DECLARED times the peak. On 2026-11-23, 3.6 of 8.3 GPU lease-hours were jobs the card ran 6% of the time or
    less, and inverse2-bagfast-v2 held 22 GiB declared for a 7 GiB peak: admission could not fix either."""
    out = ""
    if busy_share is not None and busy_share < BUSY_FLOOR:
        out += (f"; WARNING: the card ran this job's kernels {busy_share:.0%} of its lease (under "
                f"{BUSY_FLOOR:.0%}): its CPU work holds the card idle. Run the CPU stages outside the GPU job "
                f"(a cpujob before or after it), or split the job")
    if declared_gib and declared_gib > OVER_DECLARED * peak_gib:
        out += (f"; WARNING: {declared_gib:g} GiB VRAM declared for a {peak_gib:.1f} GiB peak (over "
                f"{OVER_DECLARED:g}x): it keeps other GPU jobs out for nothing. Declare --vram "
                f"{max(1, math.ceil(1.25 * peak_gib))} next time")
    return out


def main() -> int:
    label, out = sys.argv[1], sys.argv[2]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    start = time.time()
    own = Scope(INTERVAL)  # started before the command, in case it never leaves this cgroup
    child = subprocess.Popen(cmd)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda n, _f: child.send_signal(n))
    scope, wait, vram, high, full, busy, stop = own, None, [0.0], [0], [0.0], [0.0, 0], threading.Event()
    if (path := moved(child, cmd)) is not None:
        own.stop()
        scope = Scope(INTERVAL, path=path, whole=True)
        wait = time.time() - start
    elif own.path is not None and own.alone:  # this cgroup is the job's alone (an mlq attempt's scope): watch it as one
        path = own.path
    if path is not None:
        threading.Thread(target=watch_vram, args=(path, stop, vram, high, full, busy), daemon=True).start()
    code = child.wait()
    stop.set()
    scope.stop()
    report = scope.report()
    memory_high = None if path is None else limit_gib(path, "memory.high") or limit_gib(path, "memory.max")
    claim = declared(cmd)
    busy_share = busy[0] / 100 / busy[1] if busy[1] else None
    waited = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20  # KiB -> GiB
    with open(out, "a") as f:
        f.write(json.dumps({"label": label, "exit": code, "wall_s": round(time.time() - start, 1),
                            "largest_waited_rss_gb": round(waited, 2), "scope": report,
                            "wait_s": None if wait is None else round(wait, 1),
                            "vram_peak_gib": None if path is None else round(vram[0], 2),
                            "gpu_busy_share": None if busy_share is None else round(busy_share, 3),
                            "memory_high_events": None if path is None else high[0],
                            "memory_full_s": None if path is None else round(full[0], 1), "declared": claim or None,
                            "ended": time.strftime("%F %T")}) + "\n")
    summary = "no cgroup accounting" if report is None else (
        f"CPU {report['cpu_s']:.0f} s, anon peak {report['anon_peak_gb']:.1f} GiB, memory.peak "
        f"{report['memory_peak_gb'] or 0:.1f} GiB (page cache included){'' if report['dedicated'] else ', SHARED cgroup'}")
    if path is not None:
        summary += f", VRAM peak {vram[0]:.1f} GiB"
    if claim.get("mem_gib") and report is not None:
        summary += (f"; declared {claim['mem_gib']:g} GiB host (anon peak {report['anon_peak_gb'] / claim['mem_gib']:.0%} "
                    f"of it)")
    summary += vram_claim(claim.get("vram_gib"), None if path is None else vram[0])
    gpu_job = bool(claim.get("vram_gib")) or vram[0] > 0
    if gpu_job and busy_share is not None:
        summary += f", GPU busy {busy_share:.0%} of its lease"
    summary += lease_warnings(claim.get("vram_gib"), vram[0], busy_share if gpu_job else None)
    if claim.get("vram_gib") and vram[0] > claim["vram_gib"]:
        # gpuscope admits other jobs against the declaration, so a peak above it eats their room: their OOM, not ours
        summary += (f"; WARNING: VRAM peak {vram[0]:.1f} GiB exceeds the {claim['vram_gib']:g} declared, which gpuscope "
                    f"admits others against: declare --vram {math.ceil(1.1 * vram[0])} next time")
    if path is not None and high[0]:
        # memory.events `high` counts every reclaim at MemoryHigh, page cache included: a job reading mmapped stores
        # logs many at no cost. It is a throttle only when the job's own memory (anon) nears MemoryHigh, which gpuscope
        # sets 5% (at least 128 MiB) below the cap.
        # The limit in force: gpuscope's scope's, or mlq's attempt scope's (controlled admission: gpuscope's --mem is
        # then only checked against it); read at exit, so a scope gone by then falls back to gpuscope's rule.
        cap = claim.get("mem_gib")
        high_gib = memory_high or (cap and cap - max(0.125, 0.05 * cap))
        near = report is not None and high_gib and report["anon_peak_gb"] >= 0.9 * high_gib
        stalled = full[0] / max(time.time() - start - (wait or 0), 1)
        summary += (f"; WARNING: throttled at MemoryHigh {high[0]} times with anon near it (the job slowed, it did not "
                    f"fail): declare --memory-max higher, or shrink its memory" if near else
                    f"; WARNING: stalled on memory {stalled:.0%} of its run, rereading page cache its cap evicted (or the "
                    f"host's reclaim did: check host pressure) "
                    f"({high[0]} reclaims at MemoryHigh, anon {report['anon_peak_gb']:.1f} GiB): its working set, anon "
                    f"plus the file pages it rereads, does not fit; read less of the files (projection, a filter, one "
                    f"shared map) or declare the cap it needs" if report is not None and stalled >= STALL_SHARE else
                    f"; page cache reclaimed at MemoryHigh {high[0]} times at no cost (stalled {stalled:.0%} of its "
                    f"run): don't raise the cap for this")
    if wait is not None and wait > 10:
        summary += f"; {wait:.0f} s of the wall waiting for admission"
    print(f"[rss] {label}: exit {code}, {time.time() - start:.0f} s, {summary}; largest waited process {waited:.1f} GiB",
          flush=True)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
