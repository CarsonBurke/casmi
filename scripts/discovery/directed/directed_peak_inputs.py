"""Preserve the directed endpoint chemistry attached to each observed product.

Store one row per nonempty (owner, drawing, ion, boundary depth). Quantize
tanh states before reduction so indexed sums are exact and deterministic.
No explicit peak power enters the endpoint chemistry, including the pooling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.inverse import path_kernels
from scripts.discovery import (
    cleavage_fit,
    conditional_innovation_fit,
    event_fit,
    fit_routes_table,
    observed_physical_resolve,
    peak_graph_inputs,
    peak_graph_marks,
    trajectory_site_issue,
    trajectory_site_transfer,
)
from scripts.discovery.path_device import _upload as upload
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_directed_peak_competition_20261212")
BATCH = 128


def directed(state):
    """A retained directed message minus half of the corresponding leaving side."""
    reverse = state.view(-1, 2, 16).flip(1).view_as(state)
    return ((state.float() * 2 - reverse.float()) * (127 / 3)).round()


def summarize(keys, values, live, total, degree):
    count = values.new_zeros(total).index_add_(0, keys, live.float())
    summed = path_kernels.pool(keys, values, total, live.float())
    mean = (summed / (degree * count.clamp_min(1))[:, None]).round()
    # Signed int8 code: 16*log(1+n) accommodates counts up to 2889.
    number = (count.log1p() * 16).round()
    return torch.cat((number[:, None], mean), 1).to(torch.int8), (number > 127).any()


def project(state, first, second, rows, width=128, peaks=96):
    words = directed(state)
    n = rows * width * peaks
    ix = first.candidate.index_select(0, first.edge) * peaks + first.hit[:, 0].int()
    link = first.edge * 2 + first.hit[:, 2].int()
    a, bad1 = summarize(ix, path_kernels.gather(words, link), first.hit_live, n, 1)
    ix = second.candidate * peaks + second.hit[:, 0].int()
    b, bad2 = summarize(ix, path_kernels.pair_sum(words, second.link), second.hit_live, n, 2)
    return torch.stack((a, b), 1).view(rows, width, peaks, 2, 17), bad1 | bad2


def batch(net, table, ids):
    c, h, r, e = table.cap
    one = table.store.batch(ids, c, h)
    two = table.extra.batch(ids, c, r, e)
    graph = table.context.batch(table.store.index[ids], c, r, two)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = net(graph)
    z, bad = project(state, one, two, len(ids))
    return z, bad | one.overflow | two.overflow | graph.error | ~torch.isfinite(state).all()


class Writer:
    def __init__(self, role):
        self.root = ROOT / role
        self.root.mkdir(parents=True, exist_ok=False)
        self.hashes = [hashlib.sha256(), hashlib.sha256()]
        self.files = [(self.root / name).open("xb") for name in ("count", "state")]
        self.order = []
        self.n = 0

    def push(self, rows, packed):
        count = packed[..., 0].contiguous()
        states = packed[..., 1:][count > 0]
        self.n += len(states)
        self.order.append(rows)
        for array, h, f in zip((count, states), self.hashes, self.files, strict=True):
            block = array.cpu().numpy()
            h.update(block)
            f.write(memoryview(block).cast("B"))

    def close(self, role, binding):
        for f in self.files:
            f.close()
        rows = np.concatenate(self.order).astype(np.int32)
        require(np.array_equal(np.sort(rows), np.arange(len(rows))), "missing or repeated rows")
        rows.tofile(self.root / "order")
        checks = [h.hexdigest() for h in self.hashes]
        return dict(
            role=role,
            n=len(rows),
            states=self.n,
            binding=binding,
            order=sha(rows),
            count=checks[0],
            state=checks[1],
            parent=peak_graph_inputs.PINS,
        )


def fit(net):
    doc = peak_graph_inputs.proof("fit")["upstream"]
    t = fit_routes_table.Table(pin=doc["paths"], arm="joint", epochs=1, batch=BATCH)
    trajectory_site_transfer.activate(t, epochs=1, batch=BATCH)
    require(t.proof["menu"] == doc["menu"] and doc["chemistry"] == trajectory_site_transfer.PIN, "FIT change")
    rows, live, cap = cleavage_fit.schedule(t.cost, 1, BATCH)
    require(cap == t.sentinel, "changed schedule")
    order = upload(rows[0])
    ids = torch.empty_like(order[0])
    invalid = torch.zeros((), dtype=torch.bool, device="cuda")
    writer = Writer("fit")

    def step():
        route = t.router(ids)
        x, bad = batch(net, t, route.ids)
        invalid.logical_or_(bad | route.overflow)
        z = x.flatten(0, 1).index_select(0, route.address.flatten()).view(BATCH, 128, 96, 2, 17)
        return z.masked_fill(~route.valid[..., None, None, None], 0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for i in range(len(order)):
            ids.copy_(order[i])
            if i < 3:
                z = step()
            else:
                if i == 3:
                    with torch.cuda.graph(g, stream=stream):
                        z = step()
                g.replay()
            mask = live[0, i]
            writer.push(rows[0, i, mask], z if mask.all() else z[upload(mask)])
    torch.cuda.current_stream().wait_stream(stream)
    require(not invalid.item(), "bad graph state or unsupported number of assignments")
    return dict(fit=writer.close("fit", doc))


def held(net, role):
    doc = peak_graph_inputs.proof(role)
    v = observed_physical_resolve.load(role)["products"]
    src = v.source
    require(
        sha(src.sid[src.index]) == doc["rows"]
        and sha(src.values) == doc["peaks"]
        and sha(src.owners) == doc["owners"],
        "changed owner or menu",
    )
    t = trajectory_site_issue.EventTable(v, role=role, policy="products")
    order, live, cap = cleavage_fit.schedule(t.cost, 1, BATCH)
    require(cap == t.sentinel, "unexpected held schedule")
    output = torch.zeros((src.index.size, 96, 2, 17), dtype=torch.int8, device="cuda")
    invalid = torch.zeros((), dtype=torch.bool, device="cuda")
    for ids, valid in zip(order[0], live[0], strict=True):
        z, bad = batch(net, t, upload(ids))
        invalid.logical_or_(bad)
        ix = v.position[ids]
        take = (ix >= 0) & valid[:, None]
        output[upload(ix[take])] = z[upload(take)]
    require(
        np.array_equal(np.sort(v.position[v.position >= 0]), np.flatnonzero(src.index))
        and not invalid.item(),
        "bad held restoration",
    )
    writer = Writer(role)
    for i, z in enumerate(output.view(len(src.index), 128, 96, 2, 17).split(BATCH)):
        writer.push(np.arange(i * BATCH, i * BATCH + len(z)), z)
    return writer.close(role, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "held"))
    mode = parser.parse_args().mode
    with usage.Scope() as scope, torch.no_grad():
        conditional_innovation_fit.refit_model.configure()
        net = event_fit.models(conditional_innovation_fit, peak_graph_marks.FIT)["scalar"].graph
        result = fit(net) if mode == "fit" else {r: held(net, r) for r in ("history", "prospective")}
    report = dict(
        source=digest(__file__),
        fit=peak_graph_marks.FIT,
        values=result,
        scope=scope.report(),
        process=usage.process(),
        device=torch.cuda.max_memory_reserved() / 2**30,
    )
    path = ROOT / (mode + ".json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report, flush=True)
