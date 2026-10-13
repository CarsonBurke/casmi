"""Realistic v2 pooling feasibility, not quality evidence. Run exclusively through mlq."""

import argparse
import json
import time

import torch

from casmi.forward.pooling import fragment_attention


def control(q, k, v, base, member):
    w = base.float().exp()
    weighted = (w[..., None] * v.float()).flatten(-2)
    dense = member.float()
    num = torch.bmm(dense, weighted).unflatten(-1, (4, 64))
    den = torch.bmm(dense, w)[..., None].clamp_min(torch.finfo(torch.float32).tiny)
    return (num / den).flatten(-2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, default=2479)
    parser.add_argument("--fragments", type=int, default=256)
    parser.add_argument("--atoms", type=int, default=256)
    parser.add_argument("--arm", choices=("control", "query"), required=True)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    shapes = ((args.chunks, args.fragments, 4, 32), (args.chunks, args.atoms, 4, 32),
              (args.chunks, args.atoms, 4, 64), (args.chunks, args.atoms, 4))
    inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for shape in shapes]
    member = torch.rand(args.chunks, args.fragments, args.atoms, device="cuda") > 0.75
    member[:, -1] = False
    fn = torch.compile(control if args.arm == "control" else fragment_attention, fullgraph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start = time.monotonic()
    with torch.cuda.stream(stream):
        for _ in range(3):
            output = fn(*inputs, member)
            output.float().square().mean().backward()
            for x in inputs:
                x.grad = None
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    compile_seconds = time.monotonic() - start
    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(*inputs, member)
        output.float().square().mean().backward()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.iterations)]
    for begin, end in events:
        begin.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    times = torch.tensor([begin.elapsed_time(end) for begin, end in events])
    result = {"arm": args.arm, "shape": vars(args), "compile_warmup_seconds": compile_seconds,
              "forward_backward_ms_median": times.median().item(),
              "forward_backward_ms_p95": times.quantile(0.95).item(),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "output_finite": bool(torch.isfinite(output).all()),
              "gradients_finite": all(x.grad is None or bool(torch.isfinite(x.grad).all()) for x in inputs)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
