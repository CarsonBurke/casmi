"""Profile and verify mounted reconstruction on the signed catalogue without publishing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import mount_graph as graph
from scripts.discovery import mount_zstd
from scripts.discovery.mount_graph_delta import ROOT, SOURCE

CAT = Path("data/kaggle/casmi-inverse-catalogue-v1")
ISO = Path("data/kaggle/casmi-isomers-morgan2")
MOUNTED = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
ADDRESS = "d8165bbde6c8e4fec3192108d0a8112d2424fe2c047dd5a7fb46dc375f61839f"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(root, profile):
    start = perf_counter()
    workers = grant()
    manifest = CAT / "casmi-inverse-catalogue.json"
    address = ISO / "db_to_row.npy"
    if sha(manifest) != MOUNTED or sha(address) != ADDRESS:
        raise ValueError("changed inverse catalogue")
    shards = [CAT / shard["path"] for shard in json.loads(manifest.read_bytes())["shards"]]
    rows = np.load(address, allow_pickle=False)
    folder = root / "graph"
    folder.mkdir()
    os.link(SOURCE / "identity.json", folder / "identity.json")
    os.link(ROOT / "restore.bin", folder / "restore.bin")
    doc, edits = graph._inputs(folder)
    blocks = doc["blocks"]
    if profile:
        sample = np.unique(np.r_[np.linspace(0, len(blocks) - 1, 18, dtype=int), 15, 30, 137, 1384])
        size = sum(len(blob) for blob in graph._frames(shards, rows, edits, blocks, workers, sample=sample))
        print("profile", len(sample), size, "of", len(blocks), "wall", perf_counter() - start)
        return
    rebuilt = graph.build(root, shards, rows, workers=workers)
    checked = perf_counter()
    actual = sha(folder / "native.zst")
    report = dict(
        address=ADDRESS,
        catalogue=MOUNTED,
        graph=graph.PIN,
        edits=graph.DELTA,
        producer=sha(graph.__file__),
        checker=sha(__file__),
        compressor=sha(mount_zstd.__file__),
        library=mount_zstd.DIGEST,
        physical=doc["physical"],
        verified_frames=len(blocks),
        bytes=rebuilt,
        sha256=actual,
        workers=workers,
        wall_check=checked - start,
        wall_digest=perf_counter() - checked,
    )
    print(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        result = run(Path(tmp), args.profile)
    print(usage.process(), scope.report())
    if result is not None:
        result.update(scope=scope.report(), main=usage.process())
        with (ROOT / "proof.json").open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
