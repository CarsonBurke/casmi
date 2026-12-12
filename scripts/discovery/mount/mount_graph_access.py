"""Audit all mounted graph addresses without reading the authenticated graph payload twice."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from casmi import usage
from scripts.discovery import mount_graph as g
from scripts.discovery.mount_graph_check import ADDRESS, CAT, ISO, MOUNTED, ROOT, SOURCE, sha


def verify_revision():
    proof = ROOT / "proof.json"
    if sha(proof) != "2e7b3f57aea88e41bbab29bb916cdbee9301c9b38ec4103fe2fe05b2e436ca29":
        raise ValueError("changed original regeneration proof")
    original = json.loads(proof.read_bytes())
    src = Path(g.__file__).read_bytes()
    cache = b"    last_tile = np.maximum.reduceat(db_to_row, np.arange(0, DB, SHARD)) // TILE\n"
    before = src.replace(cache, b"").replace(b"if last_tile[old] < i:", b"if old < a:")
    if hashlib.sha256(before).hexdigest() != original["producer"]:
        raise ValueError("additional changes beyond shard retention")
    return original


def check():
    verified = verify_revision()
    manifest, address = CAT / "casmi-inverse-catalogue.json", ISO / "db_to_row.npy"
    grid = SOURCE / "identity.json"
    delta = ROOT / "restore.bin"
    if sha(manifest) != MOUNTED or sha(address) != ADDRESS or sha(grid) != g.PIN or sha(delta) != g.DELTA:
        raise ValueError("changed reconstruction sources")
    mapping = np.load(address, allow_pickle=False)
    edits = np.load(delta, allow_pickle=False)
    layout = json.loads(manifest.read_bytes())
    shards = [CAT / shard["path"] for shard in layout["shards"]]
    blocks = json.loads(grid.read_bytes())["blocks"]
    sizes = [
        sum(layout["files"][s.name + "/graph_" + key + ".npy"]["bytes"] for key in ("off", "idx"))
        for s in shards
    ]
    loads, old_loads = [], []
    active = set()

    def load(shard, count, mode):
        j = shards.index(shard)
        if count != layout["shards"][j]["rows"] or mode is not None:
            raise ValueError("changed loader")
        loads.append(j)
        return j

    def match(i, rows, base, first, second, delta, proof):
        start = i * g.TILE
        stop = min(g.PHYSICAL, start + g.TILE)
        if not np.array_equal(mapping[rows], np.arange(start, stop, dtype=np.int32)):
            raise ValueError("changed destination")
        a, b = int(rows.min()) // g.SHARD, int(rows.max()) // g.SHARD
        if not (first == a and second == b and base == a * g.SHARD and proof == blocks[i]):
            raise ValueError("changed source identities")
        if (delta[:, 0] < start).any() or (delta[:, 0] >= stop).any():
            raise ValueError("wrong correction frame")
        active.difference_update([j for j in active if j < a])
        for j in range(a, b + 1):
            if j not in active:
                old_loads.append(j)
                active.add(j)
        return len(rows), len(delta)

    with patch.object(g, "_load", load), patch.object(g, "_frame", match):
        rows, corrections = np.asarray(list(g._frames(shards, mapping, edits, blocks, 1))).sum(0)
    if not (loads == list(range(len(shards))) and rows == verified["physical"] and corrections == len(edits)):
        raise ValueError("unexpected mounted reads")
    return dict(
        producer=sha(g.__file__),
        verified=sha(ROOT / "proof.json"),
        addresses=int(rows),
        edits=int(corrections),
        calls=len(loads),
        original_calls=len(old_loads),
        input_bytes=sum(sizes),
        repeated_bytes=sum(sizes[i] for i in old_loads) - sum(sizes),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = check()
    result.update(scope=scope.report(), main=usage.process())
    print(result)
    with (ROOT / "addresses.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
