"""Profile `casmi.inverse.score.score_candidates` on a slice of a real scoring workload: wall, host CPU, peak VRAM and
RSS of a measured pass, then a second pass under torch.profiler (CUDA activity only) for kernel, host-to-device copy
(pageable and pinned) and GPU busy time (the union of the process's kernel and copy intervals over the wall). A first
pass over a few queries compiles first, so neither measured pass pays for it. The measured pass's scores are written
for parity (`--out`), and the profiled pass's beside them (`.repeat.parquet`: the path's own run-to-run spread).
With `--pairs`, the measured pass also hands every pair's scores to a sink (the extraction path's per-pair evidence,
with its final cross states on a fixed 1/64 of the pairs), written there for per-pair parity; that pass is for parity,
not for timing.

    python scripts/bench/inverse_score_profile.py --ckpt CKPT --candidates ROWS --queries QUERIES --spectra STORE \
        --first 100 --out OUT.parquet [--capture] [--threaded-prefetch] [--json OUT.json]
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import resource
import time
from pathlib import Path

import polars as pl
import torch


def rusage() -> tuple[float, float]:
    own, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime, kids.ru_utime + kids.ru_stime


def union(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, -float("inf")
    for a, b in sorted(intervals):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


def device_times(prof) -> dict:
    kernels, copies = [], {}
    spans = []
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        a, b = e.time_range.start / 1e6, e.time_range.end / 1e6
        spans.append((a, b))
        if e.name.startswith("Memcpy") or e.name.startswith("Memset"):
            copies.setdefault(e.name, []).append(b - a)
        else:
            kernels.append(b - a)
    return {"kernel_seconds": sum(kernels), "kernels": len(kernels),
            "copies": {k: {"seconds": sum(v), "count": len(v)} for k, v in sorted(copies.items())},
            "busy_seconds": union(spans)}


def timeline(blocks, start: float, path: Path) -> dict:
    """The measured pass's parts (`JointBlocks.timeline`, seconds from the pass's start) to `path`, and a summary:
    per part, the claim-to-slot wait (a worker waiting for its slot's turn: the consumer behind), the fill's wall
    and CPU (wall well past CPU: reads), and the filled-to-taken wait (a filled part behind an earlier one)."""
    t = blocks.timeline
    table = pl.DataFrame({"block": [p.block for p in blocks.parts], "kind": [p.kind for p in blocks.parts],
                          "lo": [p.lo for p in blocks.parts], "hi": [p.hi for p in blocks.parts],
                          "pid": t["pid"].astype("int64"), "fill_cpu": t["fill_cpu"],
                          **{k: t[k] - start for k in ("claimed", "slot", "filled", "taken")}})
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)
    fill = t["filled"] - t["slot"]
    return {"n": table.height, "workers": int(table["pid"].n_unique()), "fill_wall_seconds": float(fill.sum()),
            "fill_cpu_seconds": float(t["fill_cpu"].sum()), "slot_wait_seconds": float((t["slot"] - t["claimed"]).sum()),
            "ready_wait_seconds": float((t["taken"] - t["filled"]).sum()), "consumer_waited_seconds": blocks.waited,
            "first_taken_seconds": float(t["taken"].min() - start), "last_taken_seconds": float(t["taken"].max() - start),
            "fill_wall_by_kind": {int(k): float(fill[(table["kind"] == k).to_numpy()].sum()) for k in table["kind"].unique()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--spectra", type=Path, required=True)
    ap.add_argument("--first", type=int, default=100, help="queries of the measured slice (in qid order)")
    ap.add_argument("--warm", type=int, default=4, help="queries of the compiling pass before it")
    ap.add_argument("--capture", action="store_true", help="score through the captured (CUDA-graph) path")
    ap.add_argument("--threaded-prefetch", action="store_true")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)), help="default: the job's CPU grant")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--pairs", type=Path, help="per-pair scores (and 1/64 of the states) of the measured pass")
    ap.add_argument("--static-ring", action="store_true",
                    help="deal parts to ring workers statically (worker w: parts w, w + W, ...), the baseline")
    args = ap.parse_args()

    from casmi.inverse import score
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    device = torch.device("cuda")
    model, cfg = score.load_inverse(args.ckpt, device)
    queries = read_queries(args.queries).sort("qid")
    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles", "formula"])
    spectra = SpectrumStore(args.spectra)
    qids = queries["qid"].to_list()

    # Phase seconds of each pass: the blocks' setup (`JointBlocks.__init__`, and their planning where it exists) and the
    # spectrum encoding; the rest of the wall is the block loop (collation, upload, kernels).
    phases: dict[str, float] = {}

    def timed(owner, name, key):
        fn = getattr(owner, name)

        def wrapper(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                phases[key] = phases.get(key, 0.0) + time.perf_counter() - t
        setattr(owner, name, wrapper)

    timed(score.JointBlocks, "__init__", "blocks_init_seconds")
    if "window" in inspect.signature(score.JointBlocks.plan).parameters:  # the first window's plan is on the critical path; the others overlap
        plan = score.JointBlocks._first_plan = score.JointBlocks._ahead_plan = score.JointBlocks.plan
        timed(score.JointBlocks, "_first_plan", "blocks_plan_seconds")
        timed(score.JointBlocks, "_ahead_plan", "blocks_plan_ahead_seconds")
        score.JointBlocks.plan = lambda self, window, *a, **k: (
            self._first_plan(window, *a, **k) if window == 0 and window not in self.planned
            else self._ahead_plan(window, *a, **k) if window not in self.planned else plan(self, window, *a, **k))
    elif hasattr(score.JointBlocks, "plan"):
        timed(score.JointBlocks, "plan", "blocks_plan_seconds")
    timed(score, "encode_query_spectra", "encode_spectra_seconds")
    if args.static_ring:
        score.BatchRing = functools.partial(score.BatchRing, dynamic=False)
    made = []  # each pass's JointBlocks, for the measured pass's part timeline
    if hasattr(score.JointBlocks, "uploads"):
        uploads = score.JointBlocks.uploads
        score.JointBlocks.uploads = lambda self, *a, **k: (made.append(self), uploads(self, *a, **k))[1]
    extra = {"threaded_prefetch": True} if args.threaded_prefetch and "threaded_prefetch" in inspect.signature(
        score.score_joint).parameters else {}
    pairs: list[dict] = []

    def sink(dest, spec, scores, state):
        dest, spec = dest.cpu().numpy(), spec.cpu().numpy()
        keep = (dest * 31 + spec) % 64 == 0
        pairs.append({"dest": dest, "spec": spec, **{k: v.float().cpu().numpy() for k, v in scores.items()},
                      "state_rows": keep.nonzero()[0], "state": state.float()[torch.from_numpy(keep).to(state.device)].cpu()})

    def run(q, record=False):
        part = cands.filter(pl.col("qid").is_in(q))
        qs = queries.filter(pl.col("qid").is_in(q))
        return part, lambda: score.score_joint(model, cfg, part, qs, spectra, device, args.workers, capture=args.capture,
                                               pair_sink=sink if record else None, **extra)

    t = time.perf_counter()
    run(qids[-args.warm:])[1]()
    torch.cuda.synchronize()
    warm = time.perf_counter() - t

    if args.pairs:
        run(qids[-args.warm:], record=True)[1]()  # the sink's variant (final states) compiles here too
        pairs.clear()
    part, call = run(qids[: args.first], record=args.pairs is not None)
    phases.clear()
    torch.cuda.reset_peak_memory_stats()
    cpu0, kids0 = rusage()
    t = time.perf_counter()
    out = call()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t
    cpu1, kids1 = rusage()
    rec = {"capture": args.capture, "threaded_prefetch": args.threaded_prefetch, "workers": args.workers,
           "queries": args.first, "candidates": part.height, "warm_seconds": warm, "wall_seconds": wall,
           "cpu_seconds": cpu1 - cpu0, "children_cpu_seconds": kids1 - kids0,
           "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
           "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
           "max_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
           "cpus": len(os.sched_getaffinity(0)), "mlq_cpus": os.environ.get("MLQ_CPUS"), "phases": dict(phases)}
    if made and getattr(made[-1], "timeline", None) is not None:
        rec["static_ring"] = args.static_ring
        rec["parts"] = timeline(made[-1], t, args.out.with_suffix(".timeline.parquet"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)
    if args.pairs:
        import numpy as np

        offsets = np.cumsum([0] + [len(p["dest"]) for p in pairs])
        table = pl.DataFrame({k: np.concatenate([p[k] for p in pairs]) for k in pairs[0] if k not in ("state", "state_rows")})
        rows = np.concatenate([p["state_rows"] + o for p, o in zip(pairs, offsets, strict=False)])
        state = torch.cat([p["state"] for p in pairs]).numpy()
        table = table.with_row_index("pair").join(
            pl.DataFrame({"pair": rows.astype(np.uint32), "state": state}), on="pair", how="left").drop("pair")
        table.sort("dest", "spec").write_parquet(args.pairs)
        pairs.clear()

    if not args.no_profile:
        from torch.profiler import ProfilerActivity, profile

        phases.clear()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            t = time.perf_counter()
            again = run(qids[: args.first])[1]()
            torch.cuda.synchronize()
            pwall = time.perf_counter() - t
        rec["profiled"] = {"wall_seconds": pwall, "phases": dict(phases), **device_times(prof)}
        rec["profiled"]["busy_fraction"] = rec["profiled"]["busy_seconds"] / pwall
        rec["repeat_equal"] = all(again[c].equals(out[c]) for c in out.columns)
        again.write_parquet(args.out.with_suffix(".repeat.parquet"))
    print(json.dumps(rec, indent=1))
    if args.json:
        args.json.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
