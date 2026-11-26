"""Profile the production CPU-staged library route contraction on signed reads."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from casmi import receipt, usage
from casmi.isoformer.library_route_plan import NativeRoutePlan, staged_site_features
from casmi.isoformer.library_routes import _contract_joint_routes, _trace_joint_routes
from scripts.iso_rag.route_profile_cuda import load_cases, make_case

ARMS = ("dynamic", "cached", "staged")
RANGE = "iso_rag.staged_routes/"


def load_reads(path: Path, sha: str):
    rows, digest = load_cases(path, sha)
    reads = defaultdict(list)
    device = torch.device("cuda")
    for row in rows:
        plan = NativeRoutePlan(**row["staged"]).to(device)
        case = make_case(row, device)
        trace = _trace_joint_routes(*case.trace_args)
        features = tuple(row[name].to(device) for name in ("invariant", "displaced"))
        dims = row["inst_peak"].shape
        numerator = torch.arange(dims[0] * dims[1] * 4, device=device, dtype=torch.float32)
        cotangent = (numerator % 17 + 1).reshape(*dims[:2], 4) / 17
        reads[(case.lane, "supported" if plan.active_count else "observed-null")].append(
            (case, plan, trace, features, dims, cotangent)
        )
    return reads, digest


def replay(read, arm: str, vjp: bool, *, detach: bool = False):
    case, plan, cached, weights, dims, cotangent = read
    pi = case.pi.detach().requires_grad_(vjp)
    if arm == "staged":
        out = staged_site_features(
            case.trace_args[5].dead, case.trace_args[4].table_row, pi, plan,
            bags=dims[0], candidates=dims[1], peaks=dims[2], live_pi=not detach,
        )
    else:
        trace = _trace_joint_routes(*case.trace_args) if arm == "dynamic" else cached
        events = _contract_joint_routes(trace, pi, case.positions, case.width).reshape(*dims, 2 * case.width)
        a, b = events.chunk(2, dim=-1)
        direct, displaced = weights
        out = torch.stack((
            (direct * a).sum((-1, -2)), (direct * b).sum((-1, -2)),
            (displaced * b).sum((-1, -2)), (displaced * a).sum((-1, -2)),
        ), dim=-1)
    gradient = None
    if vjp:
        # No route work, including backward, is required on an unsupported update.
        gradient = torch.autograd.grad(out, pi, grad_outputs=cotangent)[0] if out.requires_grad else None
    return out, gradient


def parity(reads) -> dict:
    errors = defaultdict(float)
    for key, variants in reads.items():
        for read in variants:
            out, grad = replay(read, "staged", True)
            detach, _ = replay(read, "staged", False, detach=True)
            if not torch.equal(out.view(torch.int32), detach.view(torch.int32)):
                raise ValueError(f"detach/live forward mismatch on {key}")
            for arm in ("dynamic", "cached"):
                ref, ref_grad = replay(read, arm, True)
                for name, actual, expected in (("forward", out, ref), ("vjp", grad, ref_grad)):
                    if actual is None:
                        actual = torch.zeros_like(expected)
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
                    if actual.numel():
                        errors[name] = max(errors[name], float((actual.detach() - expected.detach()).abs().max()))
    return dict(errors)


def window(variants, arm, vjp, repeats):
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        for read in variants:
            replay(read, arm, vjp)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / (len(variants) * repeats)


def measure(reads, blocks, repeats):
    result = {}
    for (lane, support), variants in reads.items():
        times = {"cases": len(variants), "staged_peak_positions": [r[1].active_count for r in variants]}
        for vjp in (False, True):
            paired = []
            for i in range(blocks):
                order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
                paired.append({arm: window(variants, arm, vjp, repeats) for arm in order})
            times["forward_vjp" if vjp else "forward"] = {
                "windows_ms": paired,
                "median_ms": {arm: statistics.median(p[arm] for p in paired) for arm in ARMS},
            }
        result[f"{lane}/{support}"] = times
    return result


def synchronizations(reads):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        for (lane, support), variants in reads.items():
            for read in variants:
                for arm in ARMS:
                    with record_function(f"{RANGE}{lane}/{support}/{arm}"):
                        replay(read, arm, True)
    sync = {f"{lane}/{support}/{arm}": 0 for lane, support in reads for arm in ARMS}
    for event in profiler.events():
        if event.name.startswith("cuda") and "Synchronize" in event.name:
            parent = event.cpu_parent
            while parent is not None and not parent.name.startswith(RANGE):
                parent = parent.cpu_parent
            if parent is not None:
                sync[parent.name[len(RANGE):]] += 1
    return sync


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.blocks < 3 or args.blocks % 3 or args.repeats < 1 or args.out.exists():
        parser.error("use a new output, matched blocks in multiples of three and at least one repeat")
    with usage.Scope() as scope:
        reads, digest = load_reads(args.input, args.input_sha256)
        errors = parity(reads)
        print(json.dumps({"parity_max_abs": errors}), flush=True)
        measurements = measure(reads, args.blocks, args.repeats)
        sync = synchronizations(reads)
        report = {
            "input": digest,
            "format": "iso-rag-staged-route-profile-v1",
            "gpu": torch.cuda.get_device_name(),
            "blocks": args.blocks, "repeats": args.repeats,
            "measurements": measurements, "runtime_sync": sync, "parity_max_abs": errors,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "source": receipt.source_digests(),
            "usage": scope.report(),
        }
        receipt.write(args.out, report)
        print(json.dumps({"timings": {k: t["forward_vjp"]["median_ms"] for k, t in measurements.items()},
                          "runtime_sync": sync}), flush=True)


if __name__ == "__main__":
    main()
