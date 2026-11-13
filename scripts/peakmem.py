"""Run a command and report the peak memory of its whole process tree.

    python scripts/peakmem.py [--record FILE] [--label NAME] -- COMMAND [ARGS...]

The tree (the command and every descendant, sampled every 0.25 s from /proc) is measured three ways:
- peak tree PSS: shared pages split among their users, so it sums to what the tree costs the machine;
- peak tree RSS: shared pages counted once per process, an upper bound;
- the job's cgroup (`casmi.usage.Scope`; under `systemd-run --scope`, as mlq jobs run, it holds this tree alone:
  `dedicated`): CPU seconds of every process, forkserver pool workers included, and the kernel's `memory.peak`,
  which no spike escapes but which counts page cache; its anonymous-memory peak is sampled like the tree.
  (`getrusage` RUSAGE_CHILDREN, `/usr/bin/time -v`'s figure, is not used: it never sees a forkserver's workers.)
Sampling can miss a spike shorter than the interval; `memory.peak` cannot. One JSON line goes to stderr
and, with --record, is appended to FILE. --timeline keeps every sample and stamps the command's output (merged onto
stdout) with the same clock, to line peaks up with its stages. The exit code is the command's (128 + N if signal N
killed it).
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from casmi.usage import Scope


def tree(pid: int) -> list[int]:
    """`pid` and its live descendants."""
    out, stack = [], [pid]
    while stack:
        p = stack.pop()
        out.append(p)
        try:
            for task in Path(f"/proc/{p}/task").iterdir():
                stack += [int(c) for c in (task / "children").read_text().split()]
        except OSError:  # exited between listing and reading
            continue
    return out


def usage_kb(pid: int) -> tuple[int, int]:
    """(RSS, PSS) of one process in kB, zeros once it has exited."""
    try:
        fields = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()[1:])
    except OSError:
        return 0, 0
    return int(fields["Rss"].split()[0]), int(fields["Pss"].split()[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", type=Path, help="append the JSON result to this file")
    ap.add_argument("--label", default="", help="name recorded with the result")
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--timeline", type=Path, help="write every sample (seconds since start, tree PSS and RSS in MB)")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("no command given")

    start, scope = time.monotonic(), Scope(args.interval)
    child = subprocess.Popen(command, **({"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True,
                                          "bufsize": 1} if args.timeline is not None else {}))
    peak = {"rss_kb": 0, "pss_kb": 0, "processes": 0}
    done = threading.Event()
    samples: list[tuple[float, int, int]] = []

    def sample() -> None:
        while not done.is_set():
            pids = tree(child.pid)
            used = [usage_kb(p) for p in pids]
            rss, pss = sum(u[0] for u in used), sum(u[1] for u in used)
            if pss > peak["pss_kb"]:
                peak.update(pss_kb=pss, processes=len(pids))
            peak["rss_kb"] = max(peak["rss_kb"], rss)
            samples.append((time.monotonic() - start, pss, rss))
            done.wait(args.interval)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    if args.timeline is not None:  # stamp the command's output with the timeline's clock
        for line in child.stdout:
            sys.stdout.write(f"[{time.monotonic() - start:8.1f}s] {line}")
            sys.stdout.flush()
    code = child.wait()
    done.set()
    sampler.join()
    result = {"label": args.label, "command": command, "exit": code, "seconds": round(time.monotonic() - start, 1),
              "peak_tree_pss_mb": round(peak["pss_kb"] / 1024), "peak_tree_rss_mb": round(peak["rss_kb"] / 1024),
              "processes_at_peak": peak["processes"],
              "scope": scope.report()}
    scope.stop()
    if args.timeline is not None:
        args.timeline.write_text("seconds pss_mb rss_mb\n" + "".join(
            f"{t:.2f} {pss / 1024:.0f} {rss / 1024:.0f}\n" for t, pss, rss in samples))
    line = json.dumps(result)
    print(f"peakmem: {line}", file=sys.stderr, flush=True)
    if args.record is not None:
        with args.record.open("a") as f:
            f.write(line + "\n")
    sys.exit(code if code >= 0 else 128 - code)  # killed by signal N: 128 + N, as a shell reports it


if __name__ == "__main__":
    main()
