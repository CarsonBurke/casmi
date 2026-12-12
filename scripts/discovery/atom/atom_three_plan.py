"""Answer-free K15 physical axes, complete cubic boundary census, and MolStore cache join."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import cache, heavy_overlay, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.molstore import mol_cache
from scripts.discovery import atom_bridge_build as build
from scripts.discovery import atom_contest_data as contest
from scripts.discovery import atom_literal_council as local
from scripts.discovery import atom_two_store as two
from scripts.discovery import fit_routes_menu as fit
from scripts.discovery import ion_bridge_graph as source
from scripts.discovery import ion_two_cut_graph as cycle
from scripts.discovery import retrieval_v13
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_three_20261212")
ROLES = ("fit", "history", "prospective", "w1", "literal")
menus = contest.inputs


def binding():
    return dict(
        fit=menus.MENU,
        product=menus.CATALOGUE,
        w1=menus.PACK,
        axes=digest(contest.__file__),
        graph=build.graphs.PINS,
        bridge=two.k1.PINS,
        pair=two.PINS,
        literal=local.issued.inputs.local.literal.INPUT,
        literal_k1=local.issued.inputs.local.BRIDGES,
        literal_k2=local.issued.PAIRS,
        prefixes=local.PINS,
        program=digest(__file__),
    )


def addresses(role):
    if role == "literal":
        data = local.issued.inputs.data
        proof = read_receipt(data.ROOT / "inputs.json", local.issued.inputs.local.literal.INPUT)
        blocks = []
        selected = {}
        for name in data.PANELS:
            x = local.incumbent(name)
            with np.load(checked(data.ROOT / f"{name}.npz", proof["files"][name])) as f:
                ids = f["index"][x.top].ravel()
                require(np.array_equal(x.owner, f["owner"]), "wrong owner")
            selected[name] = sha(x.positions)
            names = local.prefix.literal.slots(name)["smiles"].gather(x.top.ravel())
            blocks.append(pl.DataFrame(dict(draw=ids, smiles=names)))
        table = pl.concat(blocks).unique("draw").sort("draw")
        require(table["draw"].min() > 0 and table["smiles"].n_unique() == len(table), "literal collision")
        return table["draw"].to_numpy(), table["smiles"], selected
    if role == "fit":
        m = fit.load(menus.MENU)
        raw = menus.Menu("fit", m.owners, m.sid, m.groups, m.valid, m.scores.astype(np.float32), m.native)
        pos = np.where(
            raw.valid[:, :15], np.arange(len(m.owners), dtype=np.int64)[:, None] * 128 + np.arange(15), -1
        )
        require(pos.shape == (70902, 15), "partial FIT")
    else:
        raw = menus.w1() if role == "w1" else menus.products()[role]
        pos, _ = contest.axes(raw)
    root = build.graphs.ROOT / role
    doc = read_receipt(root / "receipt.json", build.graphs.PINS[role])
    require(raw.identity() == doc["menu"], "changed catalogue")
    lookup = build.read(root, doc, "index", "<i4", (doc["counts"]["index"],))
    flat = pos[pos >= 0]
    ids, first, restore = np.unique(lookup[flat], return_index=True, return_inverse=True)
    values = raw.sid.ravel()[flat]
    sid = values[first]
    require(ids.min() > 0 and np.array_equal(sid[restore], values), "wrong graph address")
    if role == "w1":
        names = retrieval_v13.axes()[2].gather(sid)
        require(np.array_equal(ids, sid + 1), "wrong W1 drawing")
    else:
        names = source.catalogue(sid)
    return ids, names, {role: sha(pos)}


def native(role, pool):
    if role == "literal":
        data = local.issued.inputs.data
        proof = read_receipt(data.ROOT / "inputs.json", local.issued.inputs.local.literal.INPUT)
        g = archive.load(data.ROOT / "graphs.npz", proof["files"]["graphs"])
        return g.atom_off, g.bond_off, g.atom, g.bond
    root = build.graphs.ROOT / role
    doc = read_receipt(root / "receipt.json", build.graphs.PINS[role])
    return build.native(pool, root, doc)


def intervals(role):
    if role == "literal":
        d = local.issued.inputs
        k1 = read_receipt(d.local.ROOT / "bridges.json", d.local.BRIDGES)
        k2 = read_receipt(d.ROOT / "pairs.json", local.issued.PAIRS)
        with (
            np.load(checked(d.local.ROOT / "bridges.npz", k1["sha256"])) as a,
            np.load(checked(d.ROOT / "pairs.npz", k2["sha256"])) as b,
        ):
            return a["offsets"], b["span"], b["layout"]
    first = two.k1.ROOT / role
    a = read_receipt(first / "receipt.json", two.k1.PINS[role])
    second = two.ROOT / role
    b = read_receipt(second / "receipt.json", two.PINS[role])
    n = a["drawings"]
    return (
        build.read(first, a, "offsets", "<i4", (n + 1,)),
        build.read(second, b, "span", "<i2", (a["bridges"],)),
        build.read(second, b, "layout", "<i4", (n, 2)),
    )


@njit(cache=True)
def groups(n, edges):
    labels = cycle._labels(n, edges)
    sizes = np.zeros(len(edges), np.int32)
    reps = np.empty(len(edges), np.int32)
    nc = b = 0
    for i in range(len(edges)):
        zero = True
        for w in range(labels.shape[1]):
            if labels[i, w]:
                zero = False
                break
        if zero:
            b += 1
            continue
        c = 0
        while c < nc and not cycle._same(labels, i, reps[c]):
            c += 1
        if c == nc:
            reps[nc] = i
            nc += 1
        sizes[c] += 1
    return b, labels, reps[:nc], sizes[:nc]


@njit(cache=True, inline="always")
def triple(labels, i, j, k):
    for w in range(labels.shape[1]):
        if labels[i, w] ^ labels[j, w] != labels[k, w]:
            return False
    return True


@njit(cache=True, nogil=True)
def census(start, stop, ids, ao, bo, bond, off, span, layout, parts):
    edges = np.empty((256, 2), np.int64)
    for j in range(start, stop):
        d = ids[j]
        n = ao[d + 1] - ao[d]
        m = bo[d + 1] - bo[d]
        if n > 128 or m > 256:
            raise ValueError("graph too large")
        for t in range(m):
            x = bond[bo[d] + t]
            edges[t, 0], edges[t, 1] = x & 255, (x >> 8) & 255
        b, labels, reps, sizes = groups(n, edges[:m])
        if off[d + 1] - off[d] != b:
            raise ValueError("nonmatching bridge count")
        central = b * (b - 1) * (b - 2) // 6
        for i in range(off[d], off[d + 1]):
            lo, hi = span[i] & 127, (span[i] >> 7) & 127
            inside = 0
            for e in range(off[d], off[d + 1]):
                inside += lo < (span[e] & 127) <= hi
            central -= inside * (b - 1 - inside)
        rings = cyclic = 0
        for t in range(len(reps)):
            rings += sizes[t] * (sizes[t] - 1) // 2
            for u in range(t):
                for v in range(u):
                    if triple(labels, reps[t], reps[u], reps[v]):
                        cyclic += 2 * sizes[t] * sizes[u] * sizes[v]
        if rings != layout[d, 1] or central < 0:
            raise ValueError("nonmatching K2 count")
        parts[j, 0] = 1 + 2 * b + b * (b - 1) // 2 + 2 * rings
        parts[j, 1] = cyclic
        parts[j, 2] = rings * b
        parts[j, 3] = central


def project(role, ids, pool):
    ao, bo, _, bonds = native(role, pool)
    off, span, layout = intervals(role)
    parts = np.empty((len(ids), 4), np.int32)

    def task(start):
        census(start, min(start + 8192, len(ids)), ids, ao, bo, bonds, off, span, layout, parts)

    list(pool.map(task, range(0, len(ids), 8192)))
    return len(ao) - 1, parts


def overlay(store):
    root = store.root / "overflow_k3_v1"
    require((root / "base_generation").read_text().strip() == store.generation(), "incompatible overflow")
    return cache.CSRCache(root, None, heavy_overlay._OVERFLOW_GROUPS).columns()


def locate(names, parts):
    store = mol_cache()
    frag = store.columns()
    rows = source.addresses(store, names)
    status = np.where(rows < 0, -1, frag["status"][rows])
    extra = overlay(store)
    mapped = np.full(len(names), -1, np.int32)
    heavy = np.flatnonzero(status == 1)
    if len(heavy):
        old = extra["base_row"]
        perm = old.argsort()
        ix = perm[np.searchsorted(old[perm], rows[heavy]).clip(max=len(old) - 1)]
        mapped[heavy] = np.where(old[ix] == rows[heavy], ix, -1)
    bound = frag["frag_off"]
    size = bound[rows + 1] - bound[rows]
    count = parts[:, 1:].sum(1)
    suffix = extra["frag_off"]
    length = suffix[mapped + 1] - suffix[mapped]
    require(
        np.all((status != 0) | (size == count + parts[:, 0]))
        and np.all((status != 1) | (size == parts[:, 0]))
        and np.all((mapped < 0) | (length == count)),
        "cache count mismatch",
    )
    use = np.where(status == 0, 0, np.where(mapped >= 0, 1, 2)).astype(np.uint8)
    return (
        rows,
        mapped,
        use,
        dict(
            store=store.root.name,
            generation=store.generation(),
            rows=len(frag["status"]),
            suffix=len(extra["base_row"]),
        ),
    )


def run(pool, scope):
    arrays, records = {}, {}
    keyframes = []
    counts = []
    for role in ROLES:
        ids, names, axis = addresses(role)
        ids = ids.astype(np.int32)
        n, part = project(role, ids, pool)
        count = part[:, 1:].sum(1)
        arrays[role + "_ids"] = ids
        keyframes.append(names)
        counts.append(part)
        stats = dict(
            drawings=n,
            active=len(ids),
            axis=axis,
            parts=part.sum(0).tolist(),
            total=int(count.sum()),
            quantiles=np.quantile(count, [0.5, 0.9, 0.95, 0.99, 0.999, 1]).tolist(),
            over=int((count > 8192).sum()),
            bytes=int(count.sum()) * 8 + (n + 1) * 4 + n,
        )
        print(role, stats, usage.process(), flush=True)
        records[role] = stats
    names = pl.concat(keyframes).rename("smiles")
    unique = names.unique(maintain_order=True)
    ids = (
        names.to_frame()
        .join(unique.to_frame().with_row_index("index"), on="smiles", maintain_order="left")["index"]
        .to_numpy()
        .astype(np.int32)
    )
    parts = np.concatenate(counts)
    first = np.full(len(unique), len(ids), np.int32)
    np.minimum.at(first, ids, np.arange(len(ids), dtype=np.int32))
    require(np.array_equal(parts[first][ids], parts), "literal count drift")
    parts = parts[first]
    rows, extra, use, source_spec = locate(unique, parts)
    arrays.update(parts=parts, row=rows, extra=extra, use=use, first=first, index=ids)
    counts = parts[:, 1:].sum(1)
    count = {}
    j = 0
    for role in (*ROLES, "union"):
        ix = np.arange(len(parts)) if role == "union" else ids[j : j + len(arrays[role + "_ids"])]
        j += len(ix)
        count[role] = dict(
            drawings=np.bincount(use[ix], minlength=3).tolist(),
            products=np.bincount(use[ix], weights=counts[ix], minlength=3).astype(int).tolist(),
        )
        print(role, count[role], flush=True)
    ROOT.mkdir(exist_ok=False)
    pin = archive.save(ROOT / "plan.npz", **arrays)
    archive.publish(
        ROOT / "plan.json",
        scope,
        sha256=pin,
        binding=binding(),
        records=records,
        coverage=count,
        source=source_spec,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
        run(pool, scope)
