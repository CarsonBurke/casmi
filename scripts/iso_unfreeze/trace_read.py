"""Read own-kernel time and dispatch gaps from a warm IsoFormer training trace."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from casmi import receipt

PREFIX = "iso-unfreeze/"


def _union(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged = []
    for start, stop in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(stop, merged[-1][1])
        else:
            merged.append((start, stop))
    return merged


def _interval(event: dict) -> tuple[float, float]:
    return event["ts"], event["ts"] + event["dur"]


def _milliseconds(spans: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in spans) / 1_000


def summarize(events: list[dict]) -> dict:
    complete = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    kernels = sorted((e for e in complete if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    if not kernels:
        raise ValueError("The trace contains no CUDA kernel events. Device busy is unmeasured.")

    windows = [e for e in complete if e.get("name") == PREFIX + "trace-window"]
    window = _interval(windows[0]) if len(windows) == 1 else (kernels[0]["ts"], max(_interval(e)[1] for e in kernels))
    begin, end = window
    kernels = [e for e in kernels if begin <= e["ts"] < end]
    if not kernels:
        raise ValueError("The recorded trace window contains no CUDA kernels.")
    timings = [(a, min(b, end)) for a, b in map(_interval, kernels)]
    transfers = [(e["ts"], min(_interval(e)[1], end)) for e in complete if e.get("cat") in {"gpu_memcpy", "gpu_memset"}
                 and begin <= e["ts"] < end]
    stages = defaultdict(list)
    for e in complete:
        name = e.get("name", "")
        if name.startswith(PREFIX) and name != PREFIX + "trace-window":
            stages[e["pid"], e["tid"]].append(e)
    launches = {}
    for e in complete:
        if e.get("cat") not in {"cuda_runtime", "cuda_driver"} or "Launch" not in e.get("name", ""):
            continue
        corr = e.get("args", {}).get("correlation")
        if corr is None:
            continue
        surrounding = [s for s in stages[e["pid"], e["tid"]] if s["ts"] <= e["ts"] < _interval(s)[1]]
        stage = min(surrounding, key=lambda s: s["dur"])["name"].removeprefix(PREFIX) if surrounding else "unscoped"
        launches[corr] = e["ts"], stage

    phases = defaultdict(list)
    gaps = defaultdict(float)
    last_end = begin
    for kernel, span in zip(kernels, timings, strict=True):
        launch, stage = launches.get(kernel.get("args", {}).get("correlation"), (None, "uncorrelated"))
        phases[stage].append(span)
        if span[0] > last_end:
            if launch is None:
                gaps["uncorrelated"] += span[0] - last_end
            else:
                unsubmitted = max(0.0, min(launch, span[0]) - last_end)
                gaps["before_enqueue"] += unsubmitted
                gaps["after_enqueue"] += span[0] - last_end - unsubmitted
        last_end = max(last_end, span[1])

    kernel_ms = _milliseconds(_union(timings))
    wall_ms = (end - begin) / 1_000
    return {"window_ms": wall_ms, "window_source": "annotated" if len(windows) == 1 else "kernel envelope",
            "kernels": len(timings), "kernel_busy_ms": kernel_ms, "kernel_busy_share": kernel_ms / wall_ms,
            "transfer_busy_ms": _milliseconds(_union(transfers)),
            "kernel_or_transfer_busy_ms": _milliseconds(_union(timings + transfers)),
            "preceding_kernel_gap_ms": {group: us / 1_000 for group, us in sorted(gaps.items())},
            "tail_after_last_kernel_ms": max(0., end - last_end) / 1_000,
            "phases": {name: {"kernels": len(spans), "kernel_busy_ms": _milliseconds(_union(spans))}
                       for name, spans in sorted(phases.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = json.loads(args.trace.read_text())
    stats = summarize(data["traceEvents"])
    receipt.write(args.out, receipt.receipt({"trace": args.trace}, stats))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
