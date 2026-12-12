"""Lossless catalogue deployment CSR from the immutable drawn graph prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.structure import graph
from scripts.discovery import observed_sites as codec
from scripts.discovery import rel_sites
from scripts.discovery.observed_sites import PHYSICAL, TILE, require

ROOT = Path("data/tmp/discovery_observed_sites_20261212")
FIELDS = ("status", "atom_off", "atom", "bond_off", "bond", "bond_feat")


@njit(cache=True, inline="always")
def _label(atom):
    # Every field is retained. Validate before packing to disjoint bit ranges.
    e, degree, h, z, ar, ring, size, hyb, val = atom
    if not (
        0 <= e < 16
        and 0 <= degree <= 6
        and 0 <= h <= 7
        and -8 <= z <= 23
        and 0 <= ar <= 1
        and 0 <= ring <= 3
        and 0 <= size <= 9
        and 0 <= hyb <= 4
        and 0 <= val <= 6
    ):
        raise ValueError("unrepresentable native label")
    return (
        e
        + (degree << 4)
        + (h << 7)
        + ((z + 8) << 10)
        + (ar << 15)
        + (ring << 16)
        + (size << 18)
        + (hyb << 22)
        + (val << 25)
    )


@njit(cache=True, nogil=True)
def _encode(status, ao, atom, bo, bond, feat):
    # At most one entry per distinct atom label in this physical tile.
    lookup = np.full(131072, -1, np.int32)
    symbol = np.empty(131072, np.uint16)
    labels = np.empty((65536, 9), np.int8)
    sizes = np.empty((len(status), 2), np.uint16)
    payload = np.empty(2 * (ao[-1] - ao[0]) + 3 * (bo[-1] - bo[0]), np.uint8)
    pos = count = 0
    for i in range(len(status)):
        n, m = ao[i + 1] - ao[i], bo[i + 1] - bo[i]
        if status[i] or not (1 <= n <= 128 and 0 <= m <= 3 * n):
            raise ValueError("unsupported native size")
        sizes[i, 0], sizes[i, 1] = n, m
        for j in range(ao[i], ao[i + 1]):
            key = _label(atom[j])
            # Multiplicative high bits, then probe and verify the full word.
            slot = ((key * 2654435761) >> 15) & 131071
            while lookup[slot] >= 0 and lookup[slot] != key:
                slot = (slot + 1) & 131071
            if lookup[slot] < 0:
                if count >= len(labels):
                    raise ValueError("tile atom table overflow")
                lookup[slot] = key
                symbol[slot] = count
                for k in range(9):
                    labels[count, k] = atom[j, k]
                count += 1
            code = symbol[slot]
            payload[pos], payload[pos + 1] = code & 255, code >> 8
            pos += 2
        for j in range(bo[i], bo[i + 1]):
            u, v = bond[j]
            order, conj, ring = feat[j]
            if u >= n or v >= n or u == v or not (1 <= order <= 4 and 0 <= conj <= 1 and 0 <= ring <= 1):
                raise ValueError("invalid native bond geometry")
            flag = order - 1 + (conj << 2) + (ring << 3)
            if n <= 64:
                value = u + (v << 6) + (flag << 12)
                payload[pos], payload[pos + 1] = value & 255, value >> 8
                pos += 2
            else:
                payload[pos], payload[pos + 1], payload[pos + 2] = u, v, flag
                pos += 3
    return labels[:count], sizes, payload[:pos]


def pack(columns, a, b):
    require(0 <= a < b <= len(columns["status"]) and b - a <= TILE, "invalid tile bounds")
    ao, bo = columns["atom_off"][a : b + 1], columns["bond_off"][a : b + 1]
    require(
        0 <= ao[0] < ao[-1] <= len(columns["atom"])
        and 0 <= bo[0] <= bo[-1] <= len(columns["bond"])
        and len(columns["bond"]) == len(columns["bond_feat"])
        and np.all(ao[1:] > ao[:-1])
        and np.all(bo[1:] >= bo[:-1]),
        "invalid source offsets",
    )
    labels, sizes, payload = _encode(
        columns["status"][a:b], ao, columns["atom"], bo, columns["bond"], columns["bond_feat"]
    )
    return b"".join((len(labels).to_bytes(4, "little"), labels, sizes.astype("<u2", copy=False), payload))


def unpacked(columns, a, b):
    ao, bo = columns["atom_off"][a : b + 1], columns["bond_off"][a : b + 1]
    return dict(
        status=columns["status"][a:b],
        atom_off=ao - ao[0],
        atom=columns["atom"][ao[0] : ao[-1]],
        bond_off=bo - bo[0],
        bond=columns["bond"][bo[0] : bo[-1]],
        bond_feat=columns["bond_feat"][bo[0] : bo[-1]],
    )


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def native():
    store = graph.graph_cache()
    meta = store.root / "database.json"
    require(
        store.root.name == rel_sites.GRAPH
        and store.generation() == rel_sites.GENERATION
        and digest(meta) == rel_sites.DATABASE,
        "different drawn graph source",
    )
    identity = json.loads(meta.read_text())
    require(identity["rows"] == PHYSICAL and not identity["no_graph"], "incomplete catalogue")
    cols = store.columns()
    require(
        cols["atom_off"][PHYSICAL] == identity["atoms"] and cols["bond_off"][PHYSICAL] == identity["bonds"],
        "wrong graph prefix",
    )
    return cols


def _drop(cols, a, b):
    for name in ("atom", "bond", "bond_feat"):
        off = cols["atom_off" if name == "atom" else "bond_off"]
        rel_sites._release(cols[name], off[a], off[b])
    for name in ("status", "atom_off", "bond_off"):
        rel_sites._release(cols[name], a, b + int(name != "status"))


def tile(cols, i, profile):
    a, b = i * TILE, min(PHYSICAL, (i + 1) * TILE)
    begin = perf_counter()
    raw = pack(cols, a, b)
    packed = perf_counter()
    payload = pa.Codec("zstd", compression_level=3).compress(raw, asbytes=True)
    emitted = perf_counter()
    restored = pa.decompress(payload, len(raw), codec="zstd")
    check = codec.unpack(restored, b - a, np.arange(b - a))
    originals = unpacked(cols, a, b)
    for k in FIELDS:
        require(np.array_equal(check[k], originals[k]), f"roundtrip mismatch {k}")
    done = perf_counter()
    if profile:
        rows = np.arange(0, b - a, 11)
        selected = codec.unpack(restored, b - a, rows)
        got = rel_sites.encode(selected, np.arange(len(rows)))
        want = rel_sites.encode(originals, rows)
        require(np.array_equal(got, want), "different training site bytes")
    _drop(cols, a, b)
    return (
        payload,
        len(raw),
        np.array([packed - begin, emitted - packed, done - emitted, perf_counter() - done]),
    )


def run(stage, indices, profile):
    cols = native()
    workers = min(4, grant())
    blocks = []
    timings = np.zeros(4)

    def task(i):
        return tile(cols, i, profile)

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool, (stage / "native.zst").open("xb") as out:
        for k in range(0, len(indices), workers * 2):
            for body, size, times in pool.map(task, indices[k : k + workers * 2]):
                blocks.append((len(body), size, hashlib.sha256(body).hexdigest()))
                out.write(body)
                timings += times
                if len(blocks) % 128 == 0:
                    print("blocks", len(blocks), out.tell(), perf_counter() - start, usage.process())
    doc = dict(
        schema=codec.FORMAT,
        tile=TILE,
        physical=PHYSICAL,
        bytes=sum(b[0] for b in blocks),
        database=rel_sites.DATABASE,
        graph=rel_sites.GRAPH,
        generation=rel_sites.GENERATION,
        blocks=blocks,
        packed=sum(b[1] for b in blocks),
        reader=digest(codec.__file__),
        producer=digest(__file__),
    )
    (stage / "identity.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(
        "shape",
        len(blocks),
        doc["bytes"],
        doc["packed"],
        "workers",
        timings,
        "elapsed",
        perf_counter() - start,
        "pin",
        digest(stage / "identity.json"),
        usage.process(),
    )


def main(profile):
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / "graph"
    require(profile or (not target.exists() and not target.is_symlink()), "existing graph deployment")
    count = (PHYSICAL + TILE - 1) // TILE
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "graph"
        stage.mkdir()
        if profile:
            run(stage, np.linspace(0, count - 1, 16, dtype=int), True)
        else:
            run(stage, range(count), False)
            for file in stage.iterdir():
                file.chmod(0o444)
            stage.rename(target)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    main(parser.parse_args().profile)
