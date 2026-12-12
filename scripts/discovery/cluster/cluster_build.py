"""Batch compile fixed connectivity programs with independent provenance per block."""

import hashlib
import json
import sys
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import cluster_program as program
from scripts.discovery import cluster_order as order

BLOCK = 4096
ROOT = program.ROOT / "scheduled"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def binding():
    return dict(
        code=digest(__file__),
        program=digest(program.__file__),
        native=digest(program.SOURCE),
        order=order.PIN,
    )


def batch(role, x, i, spec):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{role}_{i}.npz"
    proof = path.with_suffix(".json")
    if proof.exists():
        meta = json.loads(proof.read_text())
        if meta["binding"] != spec or meta["pin"] != digest(path):
            raise ValueError("invalid block")
        return meta
    start = perf_counter()
    a = x.atom_off[i : i + BLOCK + 1]
    b = x.bond_off[i : i + BLOCK + 1]
    offsets, raw = program.build(
        a - a[0], b - b[0], x.src[b[0] : b[-1]], x.dst[b[0] : b[-1]], x.order[a[0] : a[-1]]
    )
    code, stat = program.pack(offsets, raw)
    lengths = np.diff(offsets)
    stats = np.column_stack((np.diff(a), x.width[i : i + len(lengths)], lengths, stat))
    with path.open("xb") as f:
        np.savez(f, code=code, offsets=offsets, stats=stats)
    meta = dict(
        binding=spec,
        pin=digest(path),
        count=len(lengths),
        quantiles=np.percentile(stats, [0, 50, 90, 99, 100], axis=0).tolist(),
        ops=np.bincount((code & 15).astype(np.int32), minlength=8).tolist(),
        sums=stats.sum(0).tolist(),
        seconds=perf_counter() - start,
    )
    with proof.open("x") as f:
        json.dump(meta, f)
    return meta


def main(profile):
    spec = binding()
    records = {}
    with usage.Scope() as scope:
        for role in order.ROLES:
            x = order.load(role)
            rows = []
            for i in range(0, len(x.position), BLOCK):
                data = batch(role, x, i, spec)
                rows.append(data)
                print(role, i, data["seconds"], data["quantiles"][-1], flush=True)
                if profile:
                    print(data)
                    return
            records[role] = rows
    if binding() != spec:
        raise ValueError("unstable code")
    path = ROOT / "receipt.json"
    with path.open("x") as f:
        json.dump(
            dict(binding=spec, records=records, scope=scope.report(), process=usage.process()), f, indent=2
        )
    print(path, digest(path), scope.report(), usage.process())


if __name__ == "__main__":
    if sys.argv[1] not in ("profile", "build"):
        raise ValueError("mode")
    main(sys.argv[1] == "profile")
