"""Secondary and primary vector message efficiency on the same immutable input."""

from __future__ import annotations

import torch

from casmi.inverse import path_fast, path_fused, path_primary, path_reader
from scripts.discovery import path_benchmark, path_fused_benchmark, path_throughput
from scripts.discovery.refit_model_data import digest, require


def profile():
    table, order = path_throughput.observed()
    released = path_reader.Reader("coupled").cuda()
    rows = path_fast.Reader("coupled").cuda()
    with torch.no_grad():
        for p in released.parameters():
            p.uniform_(-0.12, 0.12)
    del rows  # identical random draw sequence to both previous measurements
    dy = path_throughput.adjoint(table)
    route = path_fused.Reader("coupled").cuda()
    vector = path_primary.Reader("coupled").cuda()
    for m in (route, vector):
        m.load_state_dict(released.state_dict())
    models = {"issued": released, "route": route, "paired": vector}
    delta = path_fused_benchmark.precision(models, table, order)
    errors = path_benchmark.compare(released, vector, table, order, dy)
    stats = path_fused_benchmark.paired(models, table, order, dy)
    graph = torch.cuda.CUDAGraph()
    stamps = path_throughput.Trace()
    ids = order[0].clone()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()), stamps:
        stamps.tick("pack")
        y, overflow = path_throughput.step(vector, table, ids, dy, stamps)
        stamps.tick("end")
    details = stamps.read(graph, ids, order)
    require(not overflow.item() and torch.isfinite(y).all().item(), "invalid traced replay")
    require(max(delta["True"]["nz"]) == 0, "differences under deterministic reductions")
    gradients = errors["summary"]["next"]
    require(
        all(
            gradients[k][1] < 0.004 and gradients[k][2] >= 0.99999
            for k in ("parameters", "sides", "roots", "environment")
        ),
        "gradient discrepancy",
    )
    return dict(
        drift=delta,
        code=digest(path_primary.__file__),
        benchmark=digest(__file__),
        **stats,
        **details,
    )


if __name__ == "__main__":
    path_throughput.run(profile)
