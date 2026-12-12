"""Original native CPU reference against mixed packed GPU tables, all fields."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_pack, cleavage_two_pack
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_hybrid_plan as mixed
from scripts.discovery.refit_model_data import require

REFERENCE = mixed.build.ROOT.parent / "mixed_reference.json"


def original(block, table=None):
    checks = []
    start = 0
    for x, rows in zip(block.inputs, block.slots.picks, strict=True):
        sizes = block.slots.costs[start : start + len(rows)]
        take = np.unique(
            np.r_[np.linspace(0, len(rows) - 1, 64, dtype=np.int64), sizes.argmax(0), sizes.argmin(0)]
        )
        selected = rows[take]
        c, h, r, e = (int(v) for v in sizes[take].sum(0) + [13, 17, 19, 23])
        if table is None:
            one = cleavage_pack.reference(x.bridge, x.sites, selected, c, h)
            two = cleavage_two_pack.reference(x.bridge, x.two, x.sites, selected, c, r, e)
        else:
            ids = torch.as_tensor(take + start, dtype=torch.int32, device=table.peaks.device)
            one = table.store.batch(ids, c, h)
            two = table.extra.batch(ids, c, r, e)
            np.testing.assert_array_equal(table.peaks[ids].cpu().numpy(), x.bridge.values[selected])
        require(not one.overflow.item() and not two.overflow.item(), "parity sample overflow")
        checks.append(
            dict(
                n=len(take),
                ids=data.sha(selected),
                counts=[c, h, r, e],
                k1={k: data.sha(t.cpu().numpy().reshape(-1)) for k, t in one._asdict().items()},
                k2={k: data.sha(t.cpu().numpy().reshape(-1)) for k, t in two._asdict().items()},
            )
        )
        start += len(rows)
    return checks


def reference(scope):
    require(not REFERENCE.exists() and not REFERENCE.is_symlink(), "existing mixed reference")
    start = perf_counter()
    block = mixed.prepare()
    ready = perf_counter()
    print("verified", json.dumps(block.proof), ready - start, flush=True)
    audit = original(block)
    report = dict(
        proof=block.proof,
        checks=audit,
        prepare_s=ready - start,
        elapsed_s=perf_counter() - start,
        plan=data.digest(mixed.__file__),
        issuer=data.digest(__file__),
        usage=usage.process(),
        scope=scope.report(),
    )
    print("checks", json.dumps(report, allow_nan=False), flush=True)
    with REFERENCE.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    REFERENCE.chmod(0o444)
    print("reference", data.digest(REFERENCE), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        reference(scope)
