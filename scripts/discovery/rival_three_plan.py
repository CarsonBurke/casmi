"""Answer-free native K3 axis census for the union of sixteen blind catalogue masks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import atom_three_build as project
from scripts.discovery import atom_three_store as base
from scripts.discovery import rival_mask_physical as physical
from scripts.discovery import rival_mask_store as bank
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_rival_three_20261212")
BANK = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"
src = project.src
plan = src.plan
io = plan.archive


def binding():
    return dict(
        bank=BANK,
        base=base.PINS,
        project=project.binding(),
        generator=digest(project.__file__),
        planner=digest(__file__),
    )


def union(index, h, doc):
    """Use alias classes and prices only, even though the same sealed file holds labels."""
    with np.load(checked(bank.ROOT / "bank.npz", doc["bank"])) as f:
        classes, native = f["_classes"], f["_native"]
    require(
        index.shape == (bank.N, 128) and (index[:, :16] > 0).all() and h.shape == (bank.N, 16),
        "wrong indices",
    )
    use = np.zeros(doc["drawings"] + 1, bool)
    i = np.arange(bank.N)[:, None]
    active = 0
    for k in range(16):
        db, loc = bank.addresses(k, bank.N)
        keep = bank.resolve(classes, native, db, loc)
        use[h[i, loc][keep]] = True
        active += bank.N * 15 + int(keep.sum())
    require(not use[0] and active == 25342995, "blind support changed")
    return np.flatnonzero(use).astype(np.int32)


def primary():
    root = plan.build.graphs.ROOT / "fit"
    doc = plan.read_receipt(root / "receipt.json", plan.build.graphs.PINS["fit"])
    return plan.build.read(root, doc, "index", "<i4", (doc["counts"]["index"],)).reshape(-1, 128)


def census(pool, ids, g, tables):
    result = np.empty((len(ids), 4), np.int32)

    def task(i):
        plan.census(i, min(i + 8192, len(ids)), ids, g[0], g[1], g[3], *tables, result)

    list(pool.map(task, range(0, len(ids), 8192)))
    return result


def pack(graph, rows):
    out = []
    for off, words in zip(graph[:2], graph[2:], strict=True):
        dest = np.r_[np.int32(0), np.cumsum(off[rows + 1] - off[rows], dtype=np.int32)]
        a = np.empty(dest[-1], np.int32)
        project.restore(rows, off, words, dest, a)
        out.append((dest, a))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def compact(pool, left, right, source=None):
    """Compact in extension order. The native tail also numbers from one."""
    old = plan.native("fit", pool)
    if source is None:
        source = physical.render.read(bank.receipt(BANK)["render"], "render")
    local = physical.table(source, None)
    b = (local.atom_off, local.bond_off, local.atom, local.bond)
    a = pack(old, left)
    c = pack(b, right)
    return tuple(
        np.r_[x, y[1:] + x[-1]] if i < 2 else np.r_[x, y] for i, (x, y) in enumerate(zip(a, c, strict=True))
    )


def metadata(pool):
    doc = bank.receipt(BANK)
    fit = primary()
    n = base._proof("fit", base.PINS["fit"])["stats"]["drawings"]
    tail = io.load(bank.ROOT / "graphs.npz", doc["graphs"]).index
    right = union(fit, tail, doc)
    old = np.unique(fit[:, :15])
    new = np.setdiff1d(fit[:, 15], old)
    m = plan.fit.load(plan.menus.MENU)
    sid = m.sid[:, 15]
    unique, first, rev = np.unique(fit[:, 15], return_index=True, return_inverse=True)
    require(np.array_equal(sid[first[rev]], sid), "inconsistent DB sid")
    db = plan.source.catalogue(sid[first[np.searchsorted(unique, new)]])
    del m
    g = physical.render.read(doc["render"], "render")
    nonempty = np.flatnonzero(np.diff(g.off) > 0)
    require(len(nonempty) == doc["drawings"], "wrong source")
    heap, off = plan.source._gather_strings(nonempty[right - 1], g.heap, g.off)
    names = pl.Series(
        "smiles", pa.LargeStringArray.from_buffers(len(right), pa.py_buffer(off), pa.py_buffer(heap))
    )
    all_names = pl.concat([db, names])
    joined = sha(np.column_stack([fit, np.where(tail > 0, tail + n - 1, 0)]))
    print("extension", len(new), len(right), n, joined, usage.process(), flush=True)
    graph = compact(pool, new, right, g)
    ax = physical.table(g, None)
    with (
        np.load(checked(bank.ROOT / "bridges.npz", doc["bridges"])) as a,
        np.load(checked(bank.ROOT / "pairs.npz", doc["pairs"])) as b,
    ):
        part = census(
            pool, right, (ax.atom_off, ax.bond_off, ax.atom, ax.bond), (a["offsets"], b["span"], b["layout"])
        )
    del ax, g
    dbpart = census(pool, new, plan.native("fit", pool), plan.intervals("fit"))
    return (
        SimpleNamespace(db=new, h=right, parts=np.concatenate([dbpart, part])),
        graph,
        all_names,
        dict(base=n, drawings=n + doc["drawings"], index=joined),
    )


@njit(cache=True)
def hashes(graph, ids):
    result = np.empty(len(ids), np.uint64)
    for j, d in enumerate(ids):
        h = np.uint64(14695981039346656037)
        for k in range(2):
            a, b = graph[k][d], graph[k][d + 1]
            h = (h ^ np.uint64(b - a)) * np.uint64(1099511628211)
            for i in range(a, b):
                h = (h ^ np.uint64(graph[k + 2][i])) * np.uint64(1099511628211)
        result[j] = h
    return result


@njit(cache=True)
def same(a, ids, b, rows):
    for j, i in enumerate(ids):
        d = rows[j]
        for k in range(2):
            u, v = a[k][i], a[k][i + 1]
            w, z = b[k][d], b[k][d + 1]
            if v - u != z - w:
                raise ValueError("graph hash collision")
            for p in range(v - u):
                if a[k + 2][u + p] != b[k + 2][w + p]:
                    raise ValueError("graph order mismatch")


def reuse(graph, x, pool):
    keys = hashes(graph, np.arange(len(x.parts), dtype=np.int32))
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    root = first[inverse].astype(np.int32)
    twin = np.flatnonzero(root != np.arange(len(root)))
    same(graph, twin, graph, root[twin])
    require(np.array_equal(x.parts, x.parts[root]), "equivalent count drift")
    role = np.full(len(keys), -1, np.int8)
    row = np.full(len(keys), -1, np.int32)
    _, old = src.load()
    for j, (name, ids, key) in enumerate(src.roles(old)):
        native = plan.native(name, pool)
        h = hashes(native, ids)
        order = np.argsort(h)
        ix = order[np.minimum(np.searchsorted(h[order], keys), len(h) - 1)]
        matched = np.flatnonzero((role < 0) & (h[ix] == keys))
        row[matched] = ids[ix[matched]]
        role[matched] = j
        same(graph, matched, native, row[matched])
        require(np.array_equal(x.parts[matched], old.parts[key[ix[matched]]]), "base count drift")
        print("reuse", name, len(matched), usage.process(), flush=True)
        del native
    return root, role, row


def cache(names, x, selected):
    take = names.gather(selected)
    n = len(x.parts)
    row, extra, kind, spec = plan.locate(take, x.parts[selected])
    x.row = np.full(n, -1, np.int32)
    x.extra = x.row.copy()
    x.kind = np.full(n, 255, np.uint8)
    x.loc = x.row.copy()
    x.row[selected], x.extra[selected], x.kind[selected] = row, extra, kind
    missing = selected[kind == 2]
    frame = pl.DataFrame(dict(smiles=names.gather(missing), d=missing))
    for slot, table, root in src.historical(frame):
        off = np.load(root / "frag_off.npy", mmap_mode="r")
        ix = table["d"].to_numpy()
        r = table["row"].to_numpy()
        keep = (x.kind[ix] == 2) & (r >= 0) & (r < len(off) - 1)
        ix, r = ix[keep], r[keep]
        good = off[r + 1] - off[r] == x.parts[ix].sum(1)
        x.loc[ix[good]] = r[good]
        x.kind[ix[good]] = slot
        print(root, "complete", good.sum(), flush=True)
    return spec


def run(pool, scope):
    x, graph, names, info = metadata(pool)
    x.root, x.role, x.reference = reuse(graph, x, pool)
    ids = np.arange(len(x.parts), dtype=np.int32)
    selected = ids[(x.role < 0) & (x.root == ids)]
    source = cache(names, x, selected)
    count = x.parts[:, 1:].sum(1)
    info.update(
        db=len(x.db),
        generated=len(x.h),
        total=int(count.sum()),
        db_rows=int(count[: len(x.db)].sum()),
        unique=len(selected),
        maximum=int(count.max()),
        dups=int((ids != x.root).sum()),
        role=np.bincount(x.role + 1).tolist(),
        kinds=np.bincount(x.kind[selected], minlength=6).tolist(),
        rows=np.bincount(x.kind[selected], weights=count[selected], minlength=6).astype(np.int64).tolist(),
    )
    print(info, usage.process(), flush=True)
    sample = project.sample(x, x.kind)
    off = project.offsets(x, sample)
    p = np.empty(off[-1], np.int32)
    m = np.empty(off[-1], np.float32)
    profile = project.generate(dict(source=source), x, graph, x.kind, x.loc, sample, off, p, m, pool)
    ROOT.mkdir(exist_ok=True)
    pin = io.save(ROOT / "plan.npz", **vars(x), sample=sample, paths=p, mass=m)
    io.publish(
        ROOT / "plan.json",
        scope,
        sha256=pin,
        binding=binding(),
        stats=info,
        source=source,
        profile=profile,
        fit_only=True,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(6, grant())) as pool:
        run(pool, scope)
