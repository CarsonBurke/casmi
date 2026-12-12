"""Two query-independent offline preparation entry points, each under 20 GB saved output."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

try:
    import mount_catalogue_io as io
    import mount_zstd
except ImportError:
    from scripts.discovery import mount_catalogue_io as io
    from scripts.discovery import mount_zstd


def extract(base, marker, rel, path):
    key = "PREP/" + rel
    value = io.signed(base / key, marker["sha256"][key], size=marker["sizes"][key])
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        io.require(f.write(value) == len(value), "short residual extraction")


def compress_names(lengths, text, expected):
    raw = lengths.astype("<u2").tobytes() + text
    wire = mount_zstd.compress(raw)
    n, m, check = expected
    io.require(
        len(wire) == n and len(raw) == m and hashlib.sha256(wire).hexdigest() == check,
        "changed spelling range",
    )
    return wire


def names(root, idx, workers):
    proof = json.loads((root / "identity.json").read_bytes())
    smi = proof["smiles"]
    tile = proof["tile"]
    off = io.array(io.signed(idx / "smiles_off.npy", proof["sources"]["smiles_off"], size=726_573_920), "<i8")
    heap = io.Forward(idx / "smiles_heap.npy", proof["sources"]["smiles_heap"], 4_678_457_740)
    io.require(
        len(off) == io.PHYSICAL + 1
        and off[0] == 0
        and off[-1] + 128 == heap.size
        and len(smi["blocks"]) == (io.PHYSICAL + tile - 1) // tile,
        "changed structural rows",
    )
    pending = deque()
    total = hashlib.sha256()
    with heap, ThreadPoolExecutor(max_workers=workers) as pool, (root / "smiles.zst").open("xb") as out:
        heap.take(128)

        def flush():
            wire = pending.popleft().result()
            total.update(wire)
            io.require(out.write(wire) == len(wire), "incomplete names output")

        for i, block in enumerate(smi["blocks"]):
            a = i * tile
            b = min(io.PHYSICAL, a + tile)
            lengths = np.diff(off[a : b + 1])
            io.require((lengths > 0).all() and lengths.max() <= 65535, "invalid spelling intervals")
            text = heap.take(int(off[b] - off[a]))
            pending.append(pool.submit(compress_names, lengths, text, block))
            if len(pending) >= 2 * workers:
                flush()
        while pending:
            flush()
        io.require(
            out.tell() == smi["bytes"] and total.hexdigest() == smi["sha256"], "changed spelling asset"
        )


def physical(stage, source, manifest, workers, *, graph=True):
    raw, fp, idx, base = source
    for name, size in {
        "group_off": 23_406_464,
        "group_formula": 93_625_440,
        "group_mass": 23_406_456,
        "group_rep": 23_406_456,
    }.items():
        key = name + ".npy"
        (stage / key).write_bytes(io.signed(idx / key, io.GROUPS[name], size=size))
    for name in ("identity.json", "shared.npz", "key.npy", "key_rows.npy", "public.zst"):
        key = "identity/" + name
        extract(base, manifest, key, stage / key)
    names(stage / "identity", idx, workers)
    print("All physical spellings and groups verified", flush=True)
    if graph:
        try:
            import mount_graph
        except ImportError:
            from scripts.discovery import mount_graph
        for key in ("graph/identity.json", *mount_graph.EXTRA):
            extract(base, manifest, key, stage / key)
        shards, _ = io.shards(raw)
        size = mount_graph.build(stage, shards, io.inverse(fp), workers=workers)
        io.require(size == 2_497_669_208, "changed native geometry size")
        for key in mount_graph.EXTRA:
            (stage / key).unlink()
        print("All graph frames verified", size, flush=True)


def presence(stage, source, manifest, workers):
    try:
        import mount_catalogue_presence as bank
    except ImportError:
        from scripts.discovery import mount_catalogue_presence as bank
    raw, fp, idx, base = source
    for key in ("presence/receipt.json", "presence/index.npz"):
        extract(base, manifest, key, stage / key)
    shards, proof = io.shards(raw)
    size = bank.build(stage / "presence", idx, fp, shards, proof, workers)
    io.require(size == 18_186_105_604, "changed presence size")
    print("All fingerprint frames verified", size, flush=True)


def prepare(role, inputs=Path("/kaggle/input"), output=Path("/kaggle/working"), *, workers=3, graph=True):
    start = perf_counter()
    roots = io.find(inputs)
    base = roots[-1]
    manifest = json.loads(io.signed(base / "mount.json", io.MOUNT))
    io.require(1 <= workers <= 4 and role in ("presence", "physical"), "unsupported preparation")
    required = 18_186_593_327 if role == "presence" else 4_044_298_022
    if role == "physical" and not graph:
        required -= 2_497_669_208 + 118_364
    free = shutil.disk_usage(output).free
    print("Rebuild", role, "from signed native records", io.MOUNT, "available", free, flush=True)
    io.require(free >= required + (64 << 20), "insufficient saved output capacity")
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        codec = Path(tmp) / "codec.so"
        extract(base, manifest, "zstd.bin", codec)
        os.environ["CASMI_STABLE_ZSTD"] = str(codec.resolve())
        mount_zstd.library()
        if role == "presence":
            presence(stage, roots, manifest, workers)
        else:
            physical(stage, roots, manifest, workers, graph=graph)
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        sizes = {str(p.relative_to(stage)): p.stat().st_size for p in files}
        total = sum(sizes.values())
        io.require(
            total == required < 20_000_000_000
            and all(not (output / p.name).exists() for p in stage.iterdir()),
            "duplicate release or excess capacity",
        )
        for path in stage.iterdir():
            path.rename(output / path.name)
    print("Verified release", json.dumps(sizes, sort_keys=True), total, perf_counter() - start, flush=True)
    return sizes
