"""Profile the native sparse route join against contraction on identical cached traces."""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple
from collections.abc import Sequence
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from casmi import receipt, usage
from casmi.isoformer.library_routes import (
    NativeRouteIndex,
    _JointRouteTrace,
    _contract_joint_routes,
    _trace_joint_routes,
)

TENSORS = (
    "row_key", "pair_row", "pair_frag", "n_pairs", "frag_lo", "frag_hi", "peak_spec", "table_row",
    "dead", "real", "pi", "inst_peak", "active", "core", "modified", "pair_valid",
)
TRACE_RANGE = "route_profile.trace/"
OP_RANGE = "route_profile.op/"
OPS = ("nonzero", "repeat_interleave", "unique")


class _EdgeRows(NamedTuple):
    table_row: torch.Tensor


class _Posterior(NamedTuple):
    dead: torch.Tensor
    real: torch.Tensor
    pi: torch.Tensor


class Case(NamedTuple):
    lane: str
    geometry: dict
    trace_args: tuple
    pi: torch.Tensor
    upstream: torch.Tensor
    positions: int
    width: int
    cached: _JointRouteTrace | None = None


def load_cases(path: Path, expected_sha: str) -> tuple[list[dict], dict]:
    digest = receipt.file_digest(path)
    if digest["sha256"] != expected_sha:
        raise ValueError("route profile input differs from the pinned SHA-256")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    rows = payload["cases"] if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("route profile input must contain a nonempty list of cases")
    for row in rows:
        if not (
            isinstance(row, dict) and isinstance(row.get("lane"), str) and isinstance(row.get("geometry"), dict)
            and isinstance(row.get("formula_stride"), int) and row["formula_stride"] > 0
            and all(isinstance(row.get(name), torch.Tensor) for name in TENSORS)
        ):
            raise ValueError("invalid native route profile case")
    return rows, digest


def make_case(row: dict, device: torch.device) -> Case:
    t = {name: row[name].to(device) for name in TENSORS}
    route = NativeRouteIndex(t["row_key"], t["pair_row"], t["pair_frag"], t["n_pairs"])
    posterior = _Posterior(t["dead"], t["real"], t["pi"])
    args = (
        route, t["frag_lo"], t["frag_hi"], t["peak_spec"], _EdgeRows(t["table_row"]), posterior,
        t["inst_peak"], t["active"], t["core"], t["modified"], t["pair_valid"], row["formula_stride"],
    )
    positions, width = t["inst_peak"].numel(), t["pair_valid"].shape[-1]
    # Use a fixed VJP cotangent with varying values across peaks and event lanes.
    upstream = (torch.arange(positions * 2 * width, device=device, dtype=torch.int64) % 17 + 1)
    upstream = upstream.to(torch.float32).reshape(positions, 2 * width).div_(17)
    return Case(row["lane"], row["geometry"], args, t["pi"], upstream, positions, width)


def replay(case: Case, *, native: bool, vjp: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    trace = _trace_joint_routes(*case.trace_args) if native else case.cached
    pi = case.pi.detach().requires_grad_(True)
    output = _contract_joint_routes(trace, pi, case.positions, case.width)
    gradient = torch.autograd.grad(output, pi, grad_outputs=case.upstream)[0] if vjp else None
    return output, gradient


def verify_case(case: Case) -> None:
    """Warm both modes and fail closed if either replay differs."""
    a = replay(case, native=True, vjp=True)
    b = replay(case, native=False, vjp=True)
    if any(not torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(a, b, strict=True)):
        raise ValueError(f"native and cached forward or VJP differ on {case.lane} {case.geometry}")


def prepare_groups(cases: list[Case]) -> dict[str, list[Case]]:
    groups = defaultdict(list)
    first_supported = {}
    for case in cases:
        case = case._replace(cached=_trace_joint_routes(*case.trace_args))
        verify_case(case)
        support = "supported" if case.cached.selected.numel() else "observed-null"
        groups[f"{case.lane}/{support}"].append(case)
        if support == "supported":
            first_supported.setdefault(case.lane, case)
    # A lane with little observed null coverage gets one matched layout
    # with its support flag cleared to separately time the empty path.
    for lane, case in first_supported.items():
        if len(groups.get(f"{lane}/observed-null", ())) >= 2:
            continue
        args = list(case.trace_args)
        args[7] = torch.zeros_like(args[7])
        args = tuple(args)
        control = case._replace(trace_args=args, cached=_trace_joint_routes(*args))
        verify_case(control)
        groups[f"{lane}/masked-null"].append(control)
    return dict(groups)


def _window(cases: list[Case], native: bool, vjp: bool, repeats: int) -> dict:
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    begin.record()
    for _ in range(repeats):
        for case in cases:
            replay(case, native=native, vjp=vjp)
    end.record()
    end.synchronize()
    wall_ms = 1000 * (time.perf_counter() - started)
    calls = repeats * len(cases)
    return {"wall_ms": wall_ms / calls, "stream_span_ms": begin.elapsed_time(end) / calls}


def _matched_windows(groups: dict[str, list[Case]], blocks: int, repeats: int) -> dict:
    result = {}
    for group, cases in groups.items():
        arms = {}
        for vjp in (False, True):
            paired = []
            for block in range(blocks):
                order = ("native", "cached") if block % 2 == 0 else ("cached", "native")
                paired.append({
                    variant: _window(cases, variant == "native", vjp, repeats) for variant in order
                })
            arms["forward_vjp" if vjp else "forward"] = {
                "windows": paired,
                "native_wall_ms": statistics.median(row["native"]["wall_ms"] for row in paired),
                "cached_wall_ms": statistics.median(row["cached"]["wall_ms"] for row in paired),
                "paired_join_wall_ms": statistics.median(
                    row["native"]["wall_ms"] - row["cached"]["wall_ms"] for row in paired
                ),
                "paired_join_wall_fraction": statistics.median(
                    1 - row["cached"]["wall_ms"] / row["native"]["wall_ms"] for row in paired
                ),
                "paired_join_stream_span_ms": statistics.median(
                    row["native"]["stream_span_ms"] - row["cached"]["stream_span_ms"] for row in paired
                ),
            }
        result[group] = {
            "cases": len(cases),
            "case_geometry": [c.geometry for c in cases],
            "signed_peak_positions": [c.cached.selected.numel() for c in cases],
            "tracked_edges": [c.cached.tracked.numel() for c in cases],
            **arms,
        }
    return result


def _wrapped_op(name: str):
    function = getattr(torch, name)

    @functools.wraps(function)
    def run(*args, **kwargs):
        with record_function(OP_RANGE + name):
            return function(*args, **kwargs)

    return run


def _operator_profile(groups: dict[str, list[Case]], activities: Sequence[ProfilerActivity]) -> dict:
    """Instrument the join alone, independently of the uninstrumented timing."""
    wrappers = {name: _wrapped_op(name) for name in OPS}
    with profile(activities=activities) as prof:
        with ExitStack() as stack:
            for name, wrapper in wrappers.items():
                stack.enter_context(patch.object(torch, name, wrapper))
            for group, cases in groups.items():
                for case in cases:
                    with record_function(TRACE_RANGE + group):
                        _trace_joint_routes(*case.trace_args)

    joined = {
        group: {
            "calls": len(cases), "trace_cpu_us": 0., "runtime_sync_calls": 0,
            "operators": {name: {"calls": 0, "inclusive_cpu_us": 0., "runtime_sync_calls": 0} for name in OPS},
        }
        for group, cases in groups.items()
    }
    unscoped = 0
    for event in prof.events():
        name = event.name
        if name.startswith(TRACE_RANGE):
            joined[name[len(TRACE_RANGE):]]["trace_cpu_us"] += event.cpu_time_total
            continue
        is_operator = name.startswith(OP_RANGE)
        is_sync = name.startswith(("cuda", "hip")) and "Synchronize" in name
        if not (is_operator or is_sync):
            continue
        owner, operator = event.cpu_parent, None
        while owner is not None and not owner.name.startswith(TRACE_RANGE):
            if operator is None and owner.name.startswith(OP_RANGE):
                operator = owner.name[len(OP_RANGE):]
            owner = owner.cpu_parent
        if owner is None:
            unscoped += int(is_sync)
            continue
        group = joined[owner.name[len(TRACE_RANGE):]]
        if is_sync:
            group["runtime_sync_calls"] += 1
            if operator is not None:
                group["operators"][operator]["runtime_sync_calls"] += 1
        elif operator is None:
            # Child instrumentation, if any, is already included in its parent.
            values = group["operators"][name[len(OP_RANGE):]]
            values["calls"] += 1
            values["inclusive_cpu_us"] += event.cpu_time_total
    return {"groups": joined, "unscoped_runtime_sync_calls": unscoped}


def run(input_path: Path, expected_sha: str, out: Path, blocks: int, repeats: int) -> dict:
    if blocks < 2 or blocks % 2 or repeats < 1:
        raise ValueError("use a positive repeat count and an even paired block count of at least two")
    if out.exists():
        raise FileExistsError(out)
    started = time.perf_counter()
    with usage.Scope() as scope:
        rows, digest = load_cases(input_path, expected_sha)
        print(f"verified {len(rows)} signed CPU cases in {time.perf_counter() - started:.2f}s", flush=True)
        device = torch.device("cuda")
        gpu = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
        groups = prepare_groups([make_case(row, device) for row in rows])
        del rows
        print(f"resident warmup and parity ready at {time.perf_counter() - started:.2f}s", flush=True)
        measurements = _matched_windows(groups, blocks, repeats)
        print(f"paired timing completed at {time.perf_counter() - started:.2f}s", flush=True)
        timings_memory = {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        attribution = _operator_profile(groups, [ProfilerActivity.CPU, ProfilerActivity.CUDA])
        print(f"operator attribution completed at {time.perf_counter() - started:.2f}s", flush=True)
        report = {
            "format": "iso-rag-route-profile-cuda-v1", "gpu": gpu,
            "input": digest, "blocks": blocks, "repeats": repeats,
            "forward_and_vjp_bitwise": True, "measurements": measurements, "operator_profile": attribution,
            "timed_memory": timings_memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "source": receipt.source_digests(), "usage": scope.report(),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        receipt.write(out, report)
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    measurements = run(args.input.resolve(), args.input_sha256, args.out.resolve(), args.blocks, args.repeats)
    summary = {
        group: {key: value["paired_join_wall_ms"] for key, value in data.items()
                if key in ("forward", "forward_vjp")}
        for group, data in measurements.items()
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
