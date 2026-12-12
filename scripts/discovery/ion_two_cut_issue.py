"""Publish and validate two-boundary incidence on a signed physical menu."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import (
    ion_bridge,
    ion_bridge_live,
    ion_bridge_live_release,
    ion_bridge_match,
    ion_bridge_release,
)
from scripts.discovery import (
    ion_two_cut as k2,
)
from scripts.discovery import (
    ion_two_cut_build as build,
)
from scripts.discovery import (
    ion_two_cut_cache as cache,
)
from scripts.discovery import (
    ion_two_cut_graph as graph,
)
from scripts.discovery import (
    ion_two_cut_match as match,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROLES = ("fit", "receiver", "historical")
LIMIT = np.iinfo(np.int32).max


def binding(role):
    require(role in ROLES, "unknown K2 role")
    pin = ion_bridge_live_release.PIN if role == "historical" else getattr(ion_bridge_release, role.upper())
    producer = {}
    if role != "historical":
        from scripts.discovery import ion_two_cut_catalogue

        producer = ion_two_cut_catalogue.binding()
    return dict(
        schema="casmi.discovery.ion-two-cut.v1",
        role=role,
        bridge=pin,
        transfer=k2.TRANSFER,
        table=data.sha(ion_bridge_match.carriers()),
        projection=producer,
        source={
            m.__name__: data.digest(m.__file__)
            for m in (k2, build, cache, graph, match, ion_bridge_match, cache.source)
        },
        publisher=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def inputs(role, bridge=None):
    if bridge is None:
        bridge = ion_bridge_live.load() if role == "historical" else ion_bridge.load(role)
    require(bridge.role == role and binding(role)["bridge"] == bridge.sha256, "different K1 projection")
    return bridge


def _historical(single, stage, stats):
    live = ion_bridge_live.live
    physical = live.inverse_live_issue.load()["pooled"]
    names = live.drawing_names(live.source.offers()[2]["smiles"].to_numpy(), physical.drawing)
    common = live.graph.graph_cache()
    overlay = live.graph.DrawnCache(live.ROOT / "overlay" / common.root.name)
    extra = cache.graphs.addresses(overlay, names)
    secondary = np.flatnonzero(extra >= 0)
    regular = np.flatnonzero(extra < 0)
    require(len(secondary) == 430 and len(names) == len(single.sid) - 1, "wrong historical drawings")
    main = cache.graphs.addresses(common, names.gather(regular))
    require(np.all(main >= 0), "missing historical source")
    blocks = []
    with TemporaryDirectory(dir=stage) as temp:
        prefix = cache.stage(Path(temp), single, stats, names=names)
        for ids, draw, cols in (
            (regular, main, cache.graphs.columns()),
            (secondary, extra[secondary], overlay.columns()),
        ):
            order = np.argsort(draw)
            slots = (ids[order] + 1).astype(np.int32)
            partial = graph.block(
                *(cols[k] for k in build.ARGS),
                draw[order],
                slots,
                single.whole,
                single.cut_off,
                prefix.row,
                prefix.prefix,
                prefix.low,
                prefix.high,
            )
            blocks.append((slots, partial))
        inv = build.assemble(len(single.sid), blocks)
    for name in ("ring_off", "ring", "group", "exposure"):
        getattr(inv, name).tofile(stage / name)
    return inv


@njit(cache=True, nogil=True)
def _audit(off, hits):
    stats = np.zeros(10, np.int64)
    for slot in range(len(off) - 1):
        previous = -1
        for j in range(off[slot], off[slot + 1]):
            p = hits[j, 0]
            mode = hits[j, 1] >> 5
            if p >= 96 or mode >= 4 or (hits[j, 1] & 15) > 12:
                raise ValueError("invalid K2 assignment")
            stats[mode] += 1
            signature = hits[j, 2] + (hits[j, 3] << 8) + (mode << 16)
            stats[4] += signature != previous
            previous = signature
            stats[5] += (hits[j, 1] & 16) != 0
            stats[6] += (hits[j, 1] & 15) != 6
            for byte in range(4, 8, 2):
                w = hits[j, byte] | (hits[j, byte + 1] << 8)
                stats[7] += w == 32767 or w == 32768
        stats[8] += previous >= 0
        stats[9] = max(stats[9], off[slot + 1] - off[slot])
    return stats


def _align(stage, single, inv, workers):
    index = single.index
    ion_bridge_match.validate(index, single.values, single)
    table = ion_bridge_match.carriers()
    offsets = np.zeros(index.size + 1, np.int32)

    def run(begin):
        batch = slice(begin, begin + match.BLOCK)
        off, hits = match.block(index[batch], single.values[batch], single, inv, table)
        return begin * index.shape[1], off, hits, _audit(off, hits)

    stats = np.zeros(10, np.int64)
    starts = range(0, len(index), match.BLOCK)
    with (stage / "hits").open("xb") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for cursor in range(len(starts)):
            pending.append(pool.submit(run, starts[cursor]))
            if cursor + 1 < len(starts) and len(pending) < workers * 2:
                continue
            while pending:
                first, off, hits, part = pending.pop(0).result()
                end = first + len(off) - 1
                require(int(offsets[first]) + len(hits) <= LIMIT, "event CSR overflow")
                offsets[first + 1 : end + 1] = offsets[first] + off[1:]
                out.write(memoryview(hits))
                stats[:9] += part[:9]
                stats[9] = max(stats[9], part[9])
                if cursor + 1 < len(starts):
                    break
    require(
        offsets[-1] == stats[:4].sum() and not np.diff(offsets).reshape(index.shape)[index == 0].any(),
        "wrong K2 support",
    )
    offsets.tofile(stage / "off")
    return dict(
        hits=int(offsets[-1]),
        modes=stats[:4].tolist(),
        pairs=int(stats[4]),
        declared=int(stats[5]),
        shifted=int(stats[6]),
        clipped=int(stats[7]),
        supported=int(stats[8]),
        max_hits=int(stats[9]),
    )


def layout(n, positions, rows, marks):
    return dict(
        ring_off=("<i4", (n + 1,)),
        ring=("u1", (rows, 24)),
        group=("u1", (rows,)),
        exposure=("<i4", (n, 2)),
        off=("<i4", (positions + 1,)),
        hits=("u1", (marks, 8)),
    )


def publish(role, scope, prefix=None):
    header = binding(role)
    target = k2.ROOT / role
    require(not target.exists() and not target.is_symlink(), "already released")
    start = perf_counter()
    single = inputs(role)
    loaded = perf_counter()
    print("verified K1", role, single.sha256, loaded - start, flush=True)
    k2.ROOT.mkdir(exist_ok=True, parents=True)
    stats = {}
    with TemporaryDirectory(dir=k2.ROOT) as tmp:
        stage = Path(tmp) / "projection"
        stage.mkdir()
        if role == "historical":
            inv = _historical(single, stage, stats)
        else:
            from scripts.discovery import ion_two_cut_catalogue

            inv = ion_two_cut_catalogue.project(single, stage, stats, prefix)
        stats.update(
            rows=len(inv.ring),
            max_ring=int(np.diff(inv.ring_off).max()),
            exposure=inv.exposure.sum(0).tolist(),
            max_fragments=int(inv.exposure.sum(1).max()),
        )
        prepared = perf_counter()
        print("rings", stats, prepared - loaded, flush=True)
        stats.update(_align(stage, single, inv, min(grant(), 6)))
        matched = perf_counter()
        print("incidence", stats, matched - prepared, flush=True)
        files = {f.name: data.digest(f) for f in stage.iterdir()}
        require(header == binding(role), "changed K2 recipe")
        doc = dict(
            binding=header,
            menu=single.menu,
            sid=data.sha(single.sid),
            index=data.sha(single.index),
            values=data.sha(single.values),
            stats=stats,
            files=files,
            load_s=loaded - start,
            project_s=prepared - loaded,
            match_s=matched - prepared,
            hash_s=perf_counter() - matched,
            process=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(target)
    print("published", role, data.digest(target / "receipt.json"), doc["process"], doc["scope"], flush=True)


def _open(root, pin, header, single):
    require(
        len(pin) == 64
        and root.resolve() == root.absolute()
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and not p.stat().st_mode & 0o222
            for p in root.iterdir()
        ),
        "unsafe K2 projection",
    )
    with (root / "receipt.json").open("rb") as f:
        raw = f.read(16385)
    require(len(raw) <= 16384 and hashlib.sha256(raw).hexdigest() == pin, "changed K2 receipt")
    doc = json.loads(raw)
    require(
        doc["binding"] == header
        and header["role"] == single.role
        and header["bridge"] == single.sha256
        and doc["menu"] == single.menu
        and doc["sid"] == data.sha(single.sid)
        and doc["index"] == data.sha(single.index)
        and doc["values"] == data.sha(single.values),
        "different K1 axes",
    )
    stats = doc["stats"]
    spec = layout(len(single.sid), single.index.size, stats["rows"], stats["hits"])
    require(
        set(doc["files"]) == set(spec) and {p.name for p in root.iterdir()} == set(spec) | {"receipt.json"},
        "incomplete K2 data",
    )
    cols = {}
    for k, (dtype, shape) in spec.items():
        with (root / k).open("rb") as f:
            require(
                os.fstat(f.fileno()).st_size == np.prod(shape) * np.dtype(dtype).itemsize
                and hashlib.file_digest(f, "sha256").hexdigest() == doc["files"][k],
                "changed K2 data",
            )
            cols[k] = np.memmap(f, dtype, "r", shape=shape)
    require(
        cols["ring_off"][0] == cols["ring_off"][1] == cols["off"][0] == 0
        and cols["ring_off"][-1] == len(cols["ring"])
        and cols["off"][-1] == len(cols["hits"])
        and not cols["exposure"][0].any(),
        "invalid K2 padding or CSR offsets",
    )
    return k2.Inputs(**cols, role=single.role, menu=single.menu, bridge=single.sha256, sha256=pin)


def load(role, bridge=None):
    from scripts.discovery import ion_two_cut_release

    pin = getattr(ion_two_cut_release, role.upper(), "")
    header = binding(role)
    return _open(k2.ROOT / role, pin, header, inputs(role, bridge))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=ROLES)
    p.add_argument("--prefix")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    with usage.Scope() as scope:
        if args.verify:
            x = load(args.role)
            print(x.sha256, len(x.hits), usage.process())
        else:
            publish(args.role, scope, args.prefix)
    print(scope.report())
