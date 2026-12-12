"""Windowed projection and complete, sorted K3 physical incidence for signed prefixes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from scripts.discovery import atom_three_graph as geometry
from scripts.discovery import atom_three_sources as src
from scripts.discovery import ion_bridge_source as io
from scripts.discovery.atom_three_plan import ROOT, archive, read_receipt
from scripts.discovery.refit_model_data import digest, require


def binding():
    return dict(
        plan=src.PLAN,
        geometry=digest(geometry.__file__),
        sources=digest(src.__file__),
        masses=geometry.MASSES.tolist(),
    )


def sample(x, kind):
    count = x.parts[:, 1:].sum(1)
    keep = []
    for slot, limit in [(0, 8192), (1, 50), (2, 4096), (3, 30), (4, 30), (5, 30)]:
        ix = np.flatnonzero(kind == slot)
        if not len(ix):
            continue
        ordered = ix[np.argsort(x.row[ix])]
        at = max(0, (len(ordered) - limit) // 2)
        keep.extend((ordered[at : at + limit], ix[np.argsort(count[ix])[-12:]]))
    return np.unique(np.concatenate(keep)).astype(np.int32)


def generate(doc, x, graph, kind, loc, selected, offsets, path, mass, pool):
    stores, heavy = src.sources(doc)
    n = np.diff(graph[0])
    census = {}
    for slot in [0, 1, 3, 4, 5, 2]:
        ids = selected[kind[selected] == slot]
        if not len(ids):
            continue
        rows = (x.row if slot in (0, 2) else x.extra if slot == 1 else loc)[ids]
        first = frag = None
        if slot != 2:
            frag = stores[slot]
            for k in ("frag_lo", "frag_hi"):
                cache.random_access(frag[k])
            first = frag["frag_off"][rows] + (0 if slot == 1 else x.parts[ids, 0])
            order = np.argsort(first)
            first, ids = first[order], ids[order]
        batch = 128 if slot == 2 else 512

        def task(i, ids=ids, batch=batch, slot=slot, first=first, frag=frag):
            idx = ids[i : i + batch]
            traffic = 0
            if slot == 2:
                low, high, off = src.partial(x, idx, heavy)
            else:
                starts = first[i : i + len(idx)]
                off = np.r_[0, np.cumsum(offsets[idx + 1] - offsets[idx])]
                low = np.empty(off[-1], np.uint64)
                high = np.empty_like(low)
                traffic = io._fetch(frag["frag_lo"], low, starts, off, np.arange(len(idx)), gap=0)
                traffic += io._fetch(frag["frag_hi"], high, starts, off, np.flatnonzero(n[idx] > 64), gap=0)
            geometry.issue(idx, graph, x.parts, offsets, path, mass, low, high, off, slot == 2)
            return int(traffic), len(low)

        start = perf_counter()
        traffic = masks = 0
        for i, (used, read) in enumerate(pool.map(task, range(0, len(ids), batch))):
            traffic += used
            masks += read
            if i % 256 == 0:
                print(
                    slot,
                    i,
                    "/",
                    len(ids) // batch,
                    round(perf_counter() - start, 2),
                    usage.process(),
                    flush=True,
                )
        census[str(slot)] = dict(
            drawings=len(ids),
            rows=int((offsets[ids + 1] - offsets[ids]).sum()),
            seconds=perf_counter() - start,
            traffic=traffic,
            masks=masks,
        )
        print(slot, census[str(slot)], usage.process(), flush=True)
    return census


def offsets(x, selected):
    count = np.zeros(len(x.parts) + 1, np.int32)
    count[selected + 1] = x.parts[selected, 1:].sum(1)
    return count.cumsum(dtype=np.int32)


@njit(cache=True)
def restore(ids, off, values, to, out):
    for i, d in enumerate(ids):
        if off[d + 1] - off[d] != to[i + 1] - to[i]:
            raise ValueError("bad row counts")
        out[to[i] : to[i + 1]] = values[off[d] : off[d + 1]]


@njit(cache=True)
def scatter(ids, off, dest, source):
    p = 0
    for d in ids:
        k = off[d + 1] - off[d]
        dest[off[d] : off[d + 1]] = source[p : p + k]
        p += k
    if p != len(source):
        raise ValueError("incorrect sample rows")


def profile(scope, pool):
    doc, x = src.load()
    kind, loc = src.corrections(x)
    print("repair selection", np.bincount(kind), usage.process(), flush=True)
    graph = src.graph(x, pool)
    print("compact", usage.process(), flush=True)
    ids = sample(x, kind)
    off = offsets(x, ids)
    mass = np.empty(off[-1], np.float32)
    path = np.empty(off[-1], np.int32)
    report = generate(doc, x, graph, kind, loc, ids, off, path, mass, pool)
    pin = archive.save(ROOT / "sample.npz", kind=kind, loc=loc, ids=ids, paths=path, mass=mass)
    archive.publish(
        ROOT / "sample.json",
        scope,
        sha256=pin,
        binding=binding(),
        code=digest(__file__),
        report=report,
        allow_evaluation=False,
        allow_promotion=False,
    )


def full(scope, pool, pin):
    prev = read_receipt(ROOT / "sample.json", pin)
    require(prev["binding"] == binding(), "sample mismatch")
    y = archive.load(ROOT / "sample.npz", prev["sha256"])
    doc, x = src.load()
    graph = src.graph(x, pool)
    all_ids = np.arange(len(x.parts), dtype=np.int32)
    off = offsets(x, all_ids)
    mass = np.empty(off[-1], np.float32)
    path = np.empty(off[-1], np.int32)
    active = np.ones(len(x.parts), bool)
    active[y.ids] = False
    # The sample is sorted by master drawing.
    for u, v in [(y.paths, path), (y.mass, mass)]:
        scatter(y.ids, off, v, u)
    selected = all_ids[active]
    report = generate(doc, x, graph, y.kind, y.loc, selected, off, path, mass, pool)
    for role, ids, key in src.roles(x):
        stats = doc["records"][role]
        n = stats["drawings"]
        use = np.zeros(n, bool)
        use[0] = True
        use[ids] = True
        dst = np.zeros(n + 1, np.int32)
        dst[ids + 1] = np.diff(off)[key]
        np.cumsum(dst, out=dst)
        require(dst[-1] == stats["total"], "role extent")
        root = ROOT / role
        root.mkdir()

        def save(k, a, root=root):
            with (root / k).open("xb") as f:
                a.tofile(f)
            (root / k).chmod(0o444)
            return digest(root / k)

        files = {"active": save("active", use), "offsets": save("offsets", dst)}
        for k, a in [("mass", mass), ("path", path)]:
            if role == "fit":
                require(np.array_equal(key, np.arange(len(ids))), "FIT must be first")
                dest = a[: dst[-1]]
            else:
                dest = np.empty(dst[-1], a.dtype)
                restore(key, off, a, np.r_[np.int32(0), dst[ids + 1]], dest)
            files[k] = save(k, dest)
        archive.publish(
            root / "receipt.json",
            scope,
            role=role,
            stats=stats,
            binding=binding(),
            sample=pin,
            code=digest(__file__),
            report=report,
            files=files,
            allow_evaluation=False,
            allow_promotion=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample")
    args = parser.parse_args()
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(6, grant())) as pool:
        if args.sample:
            full(scope, pool, args.sample)
        else:
            profile(scope, pool)
