"""Test exact packed rank-three transition rows against the native gather."""

from __future__ import annotations

import argparse
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import trajectory_ladder
from scripts.discovery import cleavage_two_profile, path_archive, path_device
from scripts.discovery import path_ladder_table as tables
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def _fit():
    proof, columns, _, _ = path_archive.manifest("fit")
    inputs = {x.key: x for x in columns}
    idx, _, _ = inputs["sites", "index"].read()
    cuts, _, _ = inputs["bridge", "cut_off"].read()
    sizes = np.diff(cuts)[idx]
    off = np.r_[np.int32(0), sizes.ravel().cumsum(dtype=np.int32)]
    cost = sizes.sum(1)
    store = SimpleNamespace(
        width=idx.shape[1], c_off=path_device._upload(off), device=torch.device("cuda"), cost=cost[:, None]
    )
    before = perf_counter()
    ladder = tables._mount(store, tables._fit(proof))
    print("signed FIT ladder", perf_counter() - before, "rows", len(ladder.alias), flush=True)
    # Synthetic batch wrapper on the exact signed candidate lengths, exercising
    # the first, last and repeated owners. No address is taken from a score.
    bands = np.linspace(0, len(idx) - 1, 128 * 12, dtype=np.int32).reshape(12, 128)
    bands[1] = bands[0, ::-1]
    bands[2, :48] = bands[0, 0]
    cap = int(cost[bands].sum(1).max()) + 111
    candidate = np.zeros((len(bands), cap), np.int32)
    valid = np.zeros_like(candidate, bool)
    for t, row in enumerate(bands):
        indices = np.repeat(np.arange(row.size * store.width), sizes[row].ravel())
        candidate[t, : len(indices)] = indices
        valid[t, : len(indices)] = True
    return ladder, path_device._upload(bands), path_device._upload(candidate), path_device._upload(valid)


def _check(ladder, rows, candidate, valid):
    ids = rows[0].clone()
    b = SimpleNamespace(cut=valid[0].clone(), candidate=candidate[0].clone(), cut_live=valid[0].clone())

    def direct():
        return trajectory_ladder.gather(ids, ladder.width, b, ladder.c_off, ladder.alias, ladder.moments)

    graphs = [cleavage_two_profile._capture(fn) for fn in (direct, lambda: ladder(ids, b))]
    pairs = []
    for i in range(len(rows)):
        ids.copy_(rows[i])
        b.candidate.copy_(candidate[i])
        b.cut_live.copy_(valid[i])
        times = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        times[0].record()
        for j in range(2):
            graphs[j ^ (i % 2)][0].replay()
            times[j + 1].record()
        require(torch.equal(graphs[0][1], graphs[1][1]), "incorrect GPU moment row")
        pair = [times[0].elapsed_time(times[1]), times[1].elapsed_time(times[2])]
        pairs.append(pair[::-1] if i % 2 else pair)
    return dict(
        rows=int(valid.sum()),
        capacity=valid.shape[1],
        p50_p95_ms=np.percentile(pairs, [50, 95], axis=0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("fit",))
    args = p.parse_args()
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        result = _check(*_fit())
    print(
        json.dumps(
            dict(
                role=args.role,
                stats=result,
                device_gib=torch.cuda.max_memory_reserved() / 2**30,
                process=usage.process(),
                scope=scope.report(),
                table=digest(tables.__file__),
            )
        )
    )
