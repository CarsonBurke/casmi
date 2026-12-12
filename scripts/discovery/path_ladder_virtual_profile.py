"""Compare frozen raw FIT lookup kernels on the exact padded virtual addressing."""

from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import trajectory_ladder
from scripts.discovery import cleavage_two_profile, path_device
from scripts.discovery import path_ladder_virtual as route
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def _inputs():
    issue = route.issue
    binding = issue.binding()
    doc, spec = issue.bridge._manifest(binding["bridge"])
    off, index = (c.read()[0] for c in issue._columns(doc, spec, ("cut_off", "index")))
    idx = np.vstack((index, np.zeros(index.shape[1], np.int32)))
    sizes = np.diff(off)[idx]
    ptr = np.r_[np.int32(0), sizes.ravel().cumsum(dtype=np.int32)]
    cost = sizes.sum(1)
    store = SimpleNamespace(
        width=index.shape[1],
        index=path_device._upload(idx),
        c_off=path_device._upload(ptr),
        raw_off=path_device._upload(off),
        cuts=range(int(off[-1])),
        device=torch.device("cuda"),
        cost=cost[:, None],
    )
    t = SimpleNamespace(
        store=store,
        proof=dict(
            role="fit",
            virtual=len(index),
            menu=binding["menu"],
            paths=binding["paths"],
            bridges=binding["bridge"],
        ),
    )
    stats = {}
    route.attach(t, stats=stats)
    print("mounted", stats, "rows", len(t.ladder.alias), flush=True)
    shape = (12, 192)
    bands = np.linspace(0, len(index) - 1, np.prod(shape), dtype=np.int32).reshape(shape)
    bands[1] = bands[0, ::-1]
    bands[2, :48] = bands[0, 0]
    bands[3:, -23:] = len(index)
    bands[-1, :] = len(index)
    cap = int(cost[bands].sum(1).max()) + 99
    candidate = np.zeros((len(bands), cap), np.int32)
    valid = np.zeros_like(candidate, bool)
    for i, row in enumerate(bands):
        keys = np.repeat(np.arange(row.size * store.width), sizes[row].ravel())
        candidate[i, : len(keys)] = keys
        valid[i, : len(keys)] = True
    return t, path_device._upload(bands), path_device._upload(candidate), path_device._upload(valid)


def check(table, rows, candidate, valid):
    ids = rows[0].clone()
    b = SimpleNamespace(cut=valid[0].clone(), candidate=candidate[0].clone(), cut_live=valid[0].clone())
    t = table.ladder

    def direct():
        return trajectory_ladder.gather(
            ids, t.width, b, t.c_off, t.alias, t.moments
        ), table.primary.reference(ids, b)

    def fast():
        return t(ids, b), table.primary(ids, b)

    graphs = [cleavage_two_profile._capture(fn) for fn in (direct, fast)]
    times = []
    for i in range(len(rows)):
        ids.copy_(rows[i])
        b.candidate.copy_(candidate[i])
        b.cut_live.copy_(valid[i])
        ts = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        ts[0].record()
        for j in range(2):
            graphs[j ^ (i % 2)][0].replay()
            ts[j + 1].record()
        require(
            all(torch.equal(x, y) for x, y in zip(graphs[0][1], graphs[1][1], strict=True)),
            "wrong GPU lookup",
        )
        pair = [ts[j].elapsed_time(ts[j + 1]) for j in range(2)]
        times.append(pair[::-1] if i % 2 else pair)
    return dict(
        verified=int(valid.sum()),
        capacity=valid.shape[1],
        p50_p95_ms=np.percentile(times, [50, 95], axis=0).tolist(),
    )


if __name__ == "__main__":
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        results = check(*_inputs())
    print(
        results,
        digest(route.__file__),
        torch.cuda.max_memory_reserved() / 2**30,
        usage.process(),
        scope.report(),
    )
