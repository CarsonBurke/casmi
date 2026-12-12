"""Restore physical W1 molecular attributes and verify on prior axis overlaps."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from casmi import usage

from . import v13_domain_axis as axis
from .v13_domain_data import CKPT, check, publish, sha

ROOT = Path("data/tmp/discovery_v13_domain_axis_20261212")


def grade(axis, ref):
    keep = np.isfinite(ref)
    x = axis[keep].astype(float)
    y = ref[keep].astype(float)
    err = np.abs(x - y)
    rho = np.corrcoef(x, y)[0, 1]
    p50, p99, maximum = np.quantile(err, [0.5, 0.99, 1])
    out = dict(n=len(x), rho=float(rho), p50=float(p50), p99=float(p99), maximum=float(maximum))
    print(out, flush=True)
    if rho < 0.995 or p99 > 0.15 or not np.isfinite(axis).all():
        raise ValueError("projection parity")
    return out


def issue(pack):
    doc = json.loads(check(ROOT / "pack.json", pack).read_text())
    assert doc["tower"] == sha(axis.__file__)
    with np.load(check(ROOT / "batches.npz", doc["payload"]), allow_pickle=False) as f:
        vector, valid, addr, ref, counts, batches = (
            f[k] for k in ("vector", "valid", "addr", "ref", "counts", "batches")
        )
    tower, scale, projection = axis.restore(CKPT, vector, torch.device("cuda"))
    print(len(batches), counts, scale, flush=True)
    timings = {}
    reads = {}
    payload = dict(valid=valid)
    for name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        tic = time.monotonic()
        out = []
        for i, (b, n) in enumerate(zip(batches, counts, strict=True)):
            out.append(axis.project(tower, projection, torch.from_numpy(b), int(n), dtype))
            if not i:
                first = addr < n
                grade(out[0].cpu().numpy()[addr[first]] * scale, ref[first])
        distinct = torch.cat(out).cpu().numpy()
        assert len(distinct) == doc["literals"]
        timings[name] = time.monotonic() - tic
        dot = np.zeros(valid.shape, np.float32)
        dot[valid] = distinct[addr]
        values = dot * scale
        reads[name] = grade(values[valid], ref)
        suffix = "" if name == "bf16" else "_fp16"
        payload["axis" + suffix] = values
        payload["dot" + suffix] = dot
    path = ROOT / "axis.npz"
    np.savez(path, **payload)
    np.save(ROOT / "u_other.npy", vector)
    return dict(
        panel_identity=doc["panel_identity"],
        panels={"w1": doc["panel_identity"]},
        owners=doc["owners"],
        pack=pack,
        code=sha(__file__),
        tower=doc["tower"],
        model=axis.MODEL,
        vector=axis.VECTOR,
        scale=scale,
        sha256=sha(path),
        seconds=timings,
        observations=reads,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue(sys.argv[1])
    publish(ROOT / "issue.json", scope, **result)
