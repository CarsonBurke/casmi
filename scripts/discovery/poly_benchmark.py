"""Interleaved whole-detector comparisons on identical real FIT acquisitions."""

import json
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import atom_poly as trial
from scripts.discovery.refit_model_data import require


def compare(fit, length, ids):
    net = fit.net
    inp = fit.address[ids]
    raw = fit.graph.gather(inp, length)
    obs = fit.scans.observation(fit.scans.offset[ids])
    tree = fit.tree.gather(inp, length, torch.arange(len(ids), device="cuda") % 4)
    target = trial.emitter.bins(obs.mz)

    def step():
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            density = net(raw, obs, tree)
        loss = -density.gather(2, target).log().mean()
        loss.backward()
        return density

    saved = []
    graphs = []
    for flag in (False, True):
        net.stack = flag
        for _ in range(2):
            result = step()
        gradient = torch.cat([p.grad.flatten() for p in net.parameters()])
        saved.append((result.detach().clone(), gradient.detach().clone()))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            step()
        graphs.append(graph)
    errors = [float((a - b).abs().max()) for a, b in zip(*saved, strict=True)]
    relative = float((saved[0][1] - saved[1][1]).norm() / saved[0][1].norm())
    require(errors[0] < 1e-5 and relative < 0.01, "path mismatch")
    timing = []
    for i in range(24):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graphs[i % 2].replay()
        b.record()
        timing.append((a, b))
    torch.cuda.synchronize()
    ms = torch.tensor([a.elapsed_time(b) for a, b in timing]).view(-1, 2)
    return dict(
        rows=len(ids),
        length=length,
        ms=ms.median(0).values.tolist(),
        errors=errors,
        relative=relative,
        speedup=float((ms[:, 0] / ms[:, 1]).median()),
    )


if __name__ == "__main__":
    trial.base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = trial.make(None)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        results = []
        with torch.cuda.stream(stream):
            for lo, length in ((0, 24), (24, 32), (32, 48)):
                ids = fit.rows[(fit.lengths > lo) & (fit.lengths <= length)]
                results.append(compare(fit, length, ids[: min(128, 4096 // length)]))
                print(results[-1], flush=True)
        torch.cuda.current_stream().wait_stream(stream)
    print(
        json.dumps(
            dict(
                scope=scope.report(),
                process=usage.process(),
                seconds=perf_counter() - start,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
