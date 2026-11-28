"""Profile warm Python AdamW updates of an uncaptured SpecWorld training entry point."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.profiler import ProfilerActivity, profile


def kernel_time_us(events):
    """Compute the union of device kernel intervals, including overlap across streams."""
    total = finish = 0.
    for begin, end in sorted((e.time_range.start, e.time_range.end) for e in events
                             if e.device_type == torch.autograd.DeviceType.CUDA
                             and not e.is_user_annotation
                             and not e.name.startswith(("Memcpy", "Memset"))):
        total += max(0., end - max(finish, begin))
        finish = max(finish, end)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=int, required=True)
    parser.add_argument("--measure", type=int, default=3)
    parser.add_argument("--trace-summary", type=Path, required=True)
    parser.add_argument("module", choices=tuple(f"scripts.specworld.train_{name}" for name in (
        "joint", "physics", "judge", "generator", "stage1", "substructure"
    )))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if min(args.warm, args.measure) < 1:
        parser.error("positive warm and measure counts are required")
    from casmi.specworld.data import check_unsealed

    out = check_unsealed(args.trace_summary)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    measured = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_flops=True)
    updates = 0
    graphs = 0

    def after_update(optimizer, optimizer_args, optimizer_kwargs):
        nonlocal updates, graphs
        updates += 1
        if updates == args.warm:
            torch.cuda.synchronize()
            graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            measured.start()
        if updates == args.warm + args.measure:
            measured.stop()
            grouped = measured.key_averages()
            output = {
                "measure": args.measure,
                "warm": args.warm,
                "dynamo_graphs_added": torch._dynamo.utils.counters["stats"]["unique_graphs"] - graphs,
                "active_kernel_ms_per_step": kernel_time_us(measured.events()) / args.measure / 1e3,
                "top_self_cuda": grouped.table(sort_by="self_device_time_total", row_limit=24),
                "top_self_cpu": grouped.table(sort_by="self_cpu_time_total", row_limit=24),
            }
            out.write_text(json.dumps(output, indent=2) + "\n")

    with register_optimizer_step_post_hook(after_update):
        sys.argv = [args.module, *args.args]
        runpy.run_module(args.module, run_name="__main__")
    if updates < args.warm + args.measure:
        raise RuntimeError(f"trainer ran {updates} optimizer updates before the sample completed")


if __name__ == "__main__":
    main()
