"""Replay the unchanged supplied and raw signed cut orders, without scores or labels."""

from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    ion_bridge_live,
    observed_physical_resolve,
    path_archive,
    path_reader_fit,
)
from scripts.discovery import (
    path_ladder_virtual as route,
)
from scripts.discovery.refit_model_data import require


def _axis(role, v):
    if v is not None:
        return v.index, v.cut_off
    if role == "historical":
        z = ion_bridge_live.load()
        return z.index, z.cut_off
    _, cols, *_ = path_archive.manifest(role)
    arch = {c.key: c for c in cols}
    return arch["sites", "index"].read()[0], arch["bridge", "cut_off"].read()[0]


def _check(role, virtual=None):
    idx, off = _axis(role, virtual)
    size = np.diff(off)[idx]
    ptr = np.r_[np.int32(0), size.ravel().cumsum(dtype=np.int32)]
    store = SimpleNamespace(
        c_off=torch.from_numpy(ptr),
        raw_off=torch.from_numpy(off.copy()),
        index=torch.from_numpy(idx.copy()),
        width=idx.shape[1],
        cost=size.sum(1)[:, None],
        cuts=range(off[-1]),
        device=torch.device("cpu"),
    )
    table = SimpleNamespace(store=store)
    if virtual is None:
        table.proof = path_reader_fit.binding(role)
    stats = {}
    route.attach(table, role, virtual, stats=stats)
    ids = np.linspace(0, len(idx) - 1, 128, dtype=np.int32)
    ids[:2] = len(idx) - 1
    cand = np.repeat(np.arange(128 * store.width, dtype=np.int32), size[ids].ravel())
    b = SimpleNamespace(
        cut=torch.empty(len(cand), dtype=torch.uint8),
        candidate=torch.from_numpy(cand),
        cut_live=torch.ones(len(cand), dtype=torch.bool),
    )
    count = table.primary(torch.from_numpy(ids), b).view(-1, 2)
    marks = table.ladder(torch.from_numpy(ids), b)
    # Independently concatenate complete ordered raw cuts and owner spans.
    raw = np.concatenate([table.primary.codes[off[d] : off[d + 1]].numpy() for d in idx[ids].ravel()])
    ref = np.log(raw.astype(np.float32))
    require(np.array_equal(count.numpy(), np.column_stack([ref, ref])), "wrong supplied ambiguity")
    alias = np.concatenate(
        [table.ladder.alias[ptr[q * store.width] : ptr[(q + 1) * store.width]].numpy() for q in ids]
    )
    require(torch.equal(marks, table.ladder.moments[alias]), "wrong moment rows")
    print(
        role,
        virtual.policy if virtual is not None else "supplied",
        stats,
        len(cand),
        usage.process(),
        flush=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        for role in ("fit", "receiver", "historical"):
            _check(role)
        for role in ("history", "prospective"):
            for v in observed_physical_resolve.load(role).values():
                _check(role, v)
    print(scope.report())
