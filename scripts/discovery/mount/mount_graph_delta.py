"""Extract the clipped atom exceptions from verified native dictionary frames."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage

SOURCE = Path("data/tmp/discovery_observed_physical_20261212/environment/bundle/graph")
ROOT = Path("data/tmp/discovery_mount_graph_20261212")
PIN = "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b"


@njit(cache=True, nogil=True)
def _edits(start, sizes, records, h, z, lookup):
    out = []
    pos = 0
    for i in range(len(sizes)):
        n, m = sizes[i]
        for j in range(n):
            code = records[pos] + 256 * records[pos + 1]
            if lookup[code]:
                out.append((start + i, j, int(h[code]), int(z[code])))
            pos += 2
        pos += m * (2 + (n > 64))
    if pos != len(records):
        raise ValueError("native tile length")
    return out


def exceptions(raw, start, count):
    d = int.from_bytes(raw[:4], "little")
    labels = np.frombuffer(raw, "i1", d * 9, 4).reshape(d, 9)
    h, z = labels[:, 2], labels[:, 3]
    edit = (h > 4) | (z < -2) | (z > 2)
    if not edit.any():
        return []
    begin = 4 + 9 * d
    sizes = np.frombuffer(raw, "<u2", 2 * count, begin).reshape(count, 2)
    records = np.frombuffer(raw, "u1", offset=begin + 4 * count)
    return _edits(start, sizes, records, h, z, edit)


def extract(source):
    raw = (source / "identity.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("graph identity")
    doc = json.loads(raw)
    corrections = []
    with (source / "native.zst").open("rb", buffering=16 << 20) as f:
        for i, (length, size, sha) in enumerate(doc["blocks"]):
            block = f.read(length)
            if hashlib.sha256(block).hexdigest() != sha:
                raise ValueError("graph frame")
            start = i * doc["tile"]
            count = min(doc["tile"], doc["physical"] - start)
            frame = pa.decompress(block, size, codec="zstd")
            corrections.extend(exceptions(frame, start, count))
        if f.read(1):
            raise ValueError("trailing frame")
    return np.asarray(corrections, "<i4").reshape(-1, 4)


def main():
    begin = perf_counter()
    corrections = extract(SOURCE)
    ROOT.mkdir(exist_ok=True)
    target = ROOT / "restore.bin"
    with target.open("xb") as f:
        np.save(f, corrections, allow_pickle=False)
    print("corrections", len(corrections), "bytes", target.stat().st_size)
    print("affected tiles", len(np.unique(corrections[:, 0] // 65536)))
    print("affected rows", len(np.unique(corrections[:, 0])))
    print("fields", np.unique(corrections[:, 2:], axis=0, return_counts=True))
    print("sha", hashlib.sha256(target.read_bytes()).hexdigest(), "wall", perf_counter() - begin)


if __name__ == "__main__":
    with usage.Scope() as scope:
        main()
    print(usage.process(), scope.report())
