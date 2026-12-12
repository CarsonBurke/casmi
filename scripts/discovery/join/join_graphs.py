"""Reuse certified graph features after choosing candidates from one arm's own fragment scores."""

import json
import mmap
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as issue
from scripts.discovery import unified_graphs as graphs
from scripts.discovery import unified_inputs, unified_menus
from scripts.discovery import unified_writer as writer
from scripts.discovery.frontier_real import require

WIDTH = graphs.pack.bits.WIDTH


def binding():
    return dict(
        code=grammar.digest(__file__),
        builder=grammar.digest(graphs.__file__),
        reuse=grammar.digest(graphs.reuse.__file__),
        search=grammar.digest(graphs.search.__file__),
        projection=grammar.digest(graphs.pack.__file__),
        previous=graphs.reuse.SUPPORT,
        prior=writer.MENU,
        count=graphs.search.K,
        caps=graphs.pack.LEX,
    )


def aligned_rows(reference, k, exact):
    """Map new physical addresses to earlier rows by exact bytes within this formula."""
    a, b = reference["off"][k : k + 2]
    seen, where = graphs.reuse.merge(reference["exact"][a:b], exact)
    return np.where(seen, where + a, -1)


def resolve(k, rows, fresh, left, right, base, prior, reference, lex):
    """Resolve the negative local handles from expand and keep the graph draw policy invariant."""
    selected = np.concatenate(list(rows.values()))
    cached = np.unique(selected[selected >= 0])
    n = len(fresh)
    exact = np.concatenate((fresh, base["exact"][cached]))
    old = np.r_[np.full(n, -1, dtype=np.int64), cached]
    if n and len(cached):
        view = exact.view(f"V{exact.shape[1] * exact.itemsize}").ravel()
        order = np.argsort(view)
        require((view[order[1:]] != view[order[:-1]]).all(), "duplicate graph after cache match")
        exact, old = exact[order], old[order]
        inverse = np.argsort(order)
    else:
        order = inverse = np.arange(len(old))
    resolved = {}
    for i, ids in rows.items():
        local = np.where(ids < 0, -ids - 1, n + np.searchsorted(cached, ids))
        resolved[i] = np.sort(inverse[local])

    prior_rows = aligned_rows(prior, k, exact)
    reference_rows = (
        aligned_rows(reference, k, exact) if reference is not None else np.full(len(exact), -1, np.int64)
    )
    features = np.empty((len(exact), WIDTH), np.uint8)
    waiting = np.ones(len(exact), bool)
    for store, where in ((base, old), (prior, prior_rows), (reference, reference_rows)):
        exists = where >= 0
        if not exists.any():
            continue
        if store is not base:
            require(np.array_equal(store["old"][where[exists]], old[exists]), "mismatched physical lineage")
        take = waiting & exists
        features[take] = store["packed"][where[take]]
        waiting[take] = False
    if waiting.any():
        new = order[waiting]
        require((new < n).all(), "missing prior projection")
        features[waiting] = graphs.pack.encode(lex["key"], lex["length"], left[new], right[new])
    return resolved, exact, features, (old, prior_rows, reference_rows)


def physical(root, menu, meta, group):
    n = meta["unique"]
    require(np.array_equal(menu["group"], group), "misaligned inventories")
    return dict(
        off=menu["off"],
        old=menu["old"],
        exact=np.memmap(
            checked(root / "exact.i32", meta["exact"]), dtype="<i4", mode="r", shape=(n, unified_menus.WIDTH)
        ),
        packed=np.memmap(checked(root / "bits.u8", meta["bits"]), dtype="u1", mode="r", shape=(n, WIDTH)),
    )


def build(root, formula, prices, reference_pin):
    lex = graphs.pack.load()
    require(
        prices.shape == (len(formula), len(lex["key"])) and len(lex["key"]) < graphs.search.BASE,
        "incompatible prices",
    )
    previous = graphs.reuse.previous()
    inventory, base = graphs.align(formula, lex, previous)
    del previous
    group = base["group"]
    release = json.loads(checked(graphs.reuse.ROOT / "release.json", graphs.reuse.SUPPORT).read_bytes())
    require(
        release["vocab"] == graphs.pack.LEX
        and release["width"] == unified_menus.WIDTH
        and release["projection"]["count"] == len(base["exact"]),
        "unknown original support",
    )
    base["packed"] = np.memmap(
        checked(graphs.reuse.ROOT / "bits.u8", release["projection"]["sha"]),
        dtype="u1",
        mode="r",
        shape=(len(base["exact"]), WIDTH),
    )
    prior = physical(writer.ROOT, *writer.support(), group)
    reference = None
    if reference_pin:
        data, meta, _ = issue.support("structure", reference_pin)
        reference = physical(issue.ROOT / "structure", data, meta, group)
        del data
    mappings = [prices]
    for table in (base, prior, reference):
        if table is not None:
            mappings.extend((table["exact"], table["packed"]))

    index = graphs.wide.shape_index(lex["inventory"])
    tasks = enumerate(graphs.wide.pairs(index, inventory))
    require(np.bincount(group, minlength=len(inventory)).all(), "unobserved formula")

    def project(k, pairs):
        return resolve(
            k, *graphs.reuse.expand(base, lex, prices, k, index, pairs), base, prior, reference, lex
        )

    owners = [None] * len(group)
    offsets = [0]
    ids = []
    pending = 0
    workers = grant()
    with (
        (root / "exact.i32").open("xb") as a,
        (root / "bits.u8").open("xb") as b,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for rows, exact, bits, addresses in graphs.bounded(pool, tasks, project, workers * 3):
            for i, local in rows.items():
                owners[i] = local + offsets[-1]
            a.write(exact)
            b.write(bits)
            ids.append(addresses)
            offsets.append(offsets[-1] + len(exact))
            pending += len(rows)
            if pending >= 64:
                for table in mappings:
                    table._mmap.madvise(mmap.MADV_DONTNEED)
                pending = 0
    old, prior_rows, ref = (np.concatenate(axis) for axis in zip(*ids, strict=True))
    return dict(
        group=group,
        off=np.array(offsets),
        old=old,
        prior=prior_rows,
        reference=ref,
        ptr=np.r_[0, np.cumsum(list(map(len, owners)))],
        slots=np.concatenate(owners),
    )


def run(name, pin, reference_pin):
    before = perf_counter()
    require((name == "both") == bool(reference_pin), "wrong reference menu")
    doc = issue.fragment_receipt(name, pin)
    owners, formula = unified_inputs.load(issue.p.QUERIES)
    root = issue.ROOT / name
    prices = np.memmap(
        checked(root / "fragments.f32", doc["fragments"]),
        dtype="<f4",
        mode="r",
        shape=(len(owners), issue.p.SIZE),
    )
    ready = perf_counter()
    menu = build(root, formula, prices, reference_pin)
    end = perf_counter()
    unified_menus.validate(menu, len(owners))
    n = len(menu["old"])
    exact, bits = root / "exact.i32", root / "bits.u8"
    require(
        exact.stat().st_size == n * unified_menus.WIDTH * 4 and bits.stat().st_size == n * WIDTH,
        "wrong byte count",
    )
    path = root / "menu.npz"
    with path.open("xb") as f:
        np.savez(f, **menu)
    reused = {key: int((menu[key] >= 0).sum()) for key in ("old", "prior", "reference")}
    reused["any"] = int(np.logical_or.reduce([menu[key] >= 0 for key in reused]).sum())
    return dict(
        builder=binding(),
        fit=doc["binding"]["fit"],
        proxy=pin,
        reference=reference_pin,
        menu=grammar.digest(path),
        bits=grammar.digest(bits),
        exact=grammar.digest(exact),
        slots=len(menu["slots"]),
        unique=n,
        reused=reused,
        empty=int((np.diff(menu["ptr"]) == 0).sum()),
        auth_s=ready - before,
        build_s=end - ready,
        seal_s=perf_counter() - end,
    )
