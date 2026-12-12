import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from casmi.core.usage import Scope


def tree(pid: int) -> list[int]:
    out, stack = [], [pid]
    while stack:
        p = stack.pop()
        out.append(p)
        try:
            for task in Path(f"/proc/{p}/task").iterdir():
                stack += [int(c) for c in (task / "children").read_text().split()]
        except OSError:
            continue
    return out


def usage_kb(pid: int) -> tuple[int, int]:
    try:
        fields = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines()[1:])
    except OSError:
        return 0, 0
    return int(fields["Rss"].split()[0]), int(fields["Pss"].split()[0])


def main() -> None:
    ap = argparse.ArgumentParser()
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
    if args.timeline is not None:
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
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
