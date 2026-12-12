"""Bound a reversible transfer of the private residual. No model loading or external I/O."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa

from casmi import usage
from scripts.discovery import mount_zstd
from scripts.discovery.mount_graph_delta import ROOT

STAGED = Path("data/tmp/discovery_mount_catalogue_20261212/delivery")
PIN = "6da63ddbef3c2595d79c5d13c248be44b852d62fe712e01682fcaea6544b8b26"
BLOCK = 4 << 20
# (bytes per word, difference before shuffling)
SOURCES = {
    "structure.pt": (4, False),
    "transfer.pt": (4, False),
    "PREP/identity/key.npy": (1, False),
    "PREP/identity/key_rows.npy": (8, True),
    "PREP/identity/shared.npz": (4, True),
}


def planes(blob, width, delta, *, decode=False):
    if width == 1:
        return blob
    n = (len(blob) // width) * width
    x = np.frombuffer(blob, "u1", n)
    dtype = np.dtype(f"<u{width}")
    if decode:
        x = x.reshape(width, -1).T.copy().ravel()
        if delta:
            x = x.view(dtype).cumsum(dtype=dtype)
    else:
        if delta:
            x = x.view(dtype).copy()
            x[1:] -= x[:-1]
            x = x.view("u1")
        x = x.reshape(-1, width).T
    return x.tobytes() + blob[n:]


def measure(source, width, delta, expected):
    counts = np.zeros(256, np.int64)
    size = plain = total = chunks = 0
    sha = hashlib.sha256()
    while data := source.read(BLOCK):
        sha.update(data)
        counts += np.bincount(np.frombuffer(data, "u1"), minlength=256)
        plain_blob = mount_zstd.compress(data)
        choices = [data, plain_blob]
        if width != 1:
            choices.append(mount_zstd.compress(planes(data, width, delta)))
        mode = min(range(len(choices)), key=lambda i: len(choices[i]))
        blob = choices[mode]
        restored = pa.decompress(blob, len(data), codec="zstd", asbytes=True) if mode else blob
        if mode == 2:
            restored = planes(restored, width, delta, decode=True)
        if restored != data:
            raise ValueError("non-invertible block")
        size += len(data)
        plain += len(plain_blob)
        total += len(blob) + 9  # two u32 lengths and single mode byte
        chunks += 1
    if sha.hexdigest() != expected:
        raise ValueError("payload differs from residual")
    p = counts[counts > 0] / size
    return dict(
        bytes=size, identity_zstd=plain, best=total, chunks=chunks, marginal_bits=float(-p @ np.log2(p))
    )


def inspect():
    begin = perf_counter()
    manifest = (STAGED / "mount.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != PIN:
        raise ValueError("unexpected residual")
    meta = json.loads(manifest)
    measured = {}
    with tarfile.open(STAGED / "residual/residual.tar", "r:") as tar:
        for name, rule in SOURCES.items():
            with tar.extractfile(name) as src:
                measured[name] = measure(src, *rule, meta["sha256"][name])
    size = sum(meta["sizes"].values())
    projected = size + sum(t["best"] - t["bytes"] for t in measured.values())
    return dict(
        manifest=PIN, original=size, projected=projected, checks=measured, seconds=perf_counter() - begin
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = inspect()
    report.update(main=usage.process(), scope=scope.report())
    with (ROOT / "entropy.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report)
